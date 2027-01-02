// Stage 5b: Metal (GPU) kernels for Dart, called through dart:ffi.
//
// Metal is an Objective-C framework, so this file is the thin layer that
// gives Dart plain C functions to call. Buffers use shared storage: on
// Apple Silicon the CPU and GPU see the same memory, so Dart writes weights
// and inputs through `lab_gpu_contents` and the GPU reads them without a
// copy. Objects are referred to by integer handles.
//
// Two kinds of entry points:
//
// * Measurements (`lab_metal_gemv_q8`, `_batch`, `_touch`): each call is a
//   whole command buffer, committed and waited for.
// * The forward pass: Dart opens a command buffer (`lab_gpu_begin`),
//   encodes one kernel per call (`lab_gpu_enc_*`) and commits it
//   (`lab_gpu_commit`). Dart decides the graph; this layer only records
//   it. The encoder is serial, so each dispatch sees the previous one's
//   writes.
//
// The shader source is compiled at start-up (newLibraryWithSource), so no
// offline Metal compiler is needed to build this library.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <unistd.h>

static NSString* const kSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint ROWS_PER_GROUP = 8;  // one SIMD group (32 threads) per row

// y = W x for Q8 weights: per row, blocks of 32 int8 values share a float
// scale (the layout of lab_quantize_q8). Inputs stay float. Lane l of a
// row's SIMD group handles blocks l, l + 32, ...; consecutive lanes read
// consecutive 32-byte blocks, so a SIMD group reads 1 KB contiguously.
kernel void gemv_q8(device const char* qs [[buffer(0)]],
                    device const float* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant uint& rows [[buffer(4)]],
                    constant uint& cols [[buffer(5)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group * ROWS_PER_GROUP + simd;
  if (row >= rows) return;
  const uint blocks = cols / 32;
  device const char4* q4 = (device const char4*)(qs + (ulong)row * cols);
  device const float4* x4 = (device const float4*)x;
  device const float* s = scales + (ulong)row * blocks;
  float acc = 0.0f;
  for (uint b = lane; b < blocks; b += 32) {
    float sum = 0.0f;
    for (uint k = 0; k < 8; k++) {
      sum += dot(float4(q4[b * 8 + k]), x4[b * 8 + k]);
    }
    acc += sum * s[b];
  }
  acc = simd_sum(acc);
  if (lane == 0) y[row] = acc;
}

constant uint GEMM_TOKENS = 8;
constant uint GEMM_ROWS = 4;

struct GemmParams {
  uint rows;
  uint cols;
  uint n;
};

// Y = X W^T for n tokens (X [n, cols], Y [n, rows]), Q8 weights as in
// gemv_q8. A SIMD group computes GEMM_ROWS rows for up to GEMM_TOKENS
// tokens: each weight block is read once per GEMM_TOKENS tokens, and each
// input block once per GEMM_ROWS rows. Every (row, token) is computed with
// gemv_q8's arithmetic in the same order, so results match it bit for bit.
kernel void gemm_q8(device const char* qs [[buffer(0)]],
                    device const float* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant GemmParams& p [[buffer(4)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (group.x * ROWS_PER_GROUP + simd) * GEMM_ROWS;
  if (row0 >= p.rows) return;
  const uint rn = min(GEMM_ROWS, p.rows - row0);
  const uint t0 = group.y * GEMM_TOKENS;
  const uint tn = min(GEMM_TOKENS, p.n - t0);
  const uint blocks = p.cols / 32;
  const uint cols4 = p.cols / 4;
  device const char4* q4 = (device const char4*)(qs + (ulong)row0 * p.cols);
  device const float4* x4 = (device const float4*)x + (ulong)t0 * cols4;
  device const float* s = scales + (ulong)row0 * blocks;
  float acc[GEMM_ROWS][GEMM_TOKENS];
  for (uint r = 0; r < GEMM_ROWS; r++) {
    for (uint t = 0; t < GEMM_TOKENS; t++) acc[r][t] = 0.0f;
  }
  for (uint b = lane; b < blocks; b += 32) {
    char4 w[GEMM_ROWS][8];
    float scale[GEMM_ROWS];
    for (uint r = 0; r < GEMM_ROWS; r++) {
      if (r >= rn) break;
      for (uint k = 0; k < 8; k++) w[r][k] = q4[(ulong)r * cols4 + b * 8 + k];
      scale[r] = s[(ulong)r * blocks + b];
    }
    for (uint t = 0; t < GEMM_TOKENS; t++) {
      if (t >= tn) break;
      device const float4* xt = x4 + (ulong)t * cols4 + b * 8;
      float4 xv[8];
      for (uint k = 0; k < 8; k++) xv[k] = xt[k];
      for (uint r = 0; r < GEMM_ROWS; r++) {
        if (r >= rn) break;
        float sum = 0.0f;
        for (uint k = 0; k < 8; k++) sum += dot(float4(w[r][k]), xv[k]);
        acc[r][t] += sum * scale[r];
      }
    }
  }
  for (uint r = 0; r < rn; r++) {
    for (uint t = 0; t < tn; t++) {
      const float v = simd_sum(acc[r][t]);
      if (lane == 0) y[(ulong)(t0 + t) * p.rows + row0 + r] = v;
    }
  }
}

// Q4 weights (lab_quantize_q4's layout): per row, 16 bytes of nibbles and
// one half scale per block of 32. Weight k of a block is the low nibble of
// byte k and weight k + 16 the high one, worth d * (q - 8). Word k of the
// block's uint4 holds weights 4k..4k+3 low and 16+4k..19+4k high, so it
// meets inputs x[k] and x[4 + k].
static float q4_block_dot(uint4 w, thread const float4* x) {
  float sum = 0.0f;
  for (uint k = 0; k < 4; k++) {
    const uint v = w[k];
    const float4 lo = float4(v & 15, (v >> 8) & 15, (v >> 16) & 15, (v >> 24) & 15) - 8.0f;
    const float4 hi = float4((v >> 4) & 15, (v >> 12) & 15, (v >> 20) & 15, v >> 28) - 8.0f;
    sum += dot(lo, x[k]) + dot(hi, x[4 + k]);
  }
  return sum;
}

// gemv_q8 for Q4 weights.
kernel void gemv_q4(device const uint4* qs [[buffer(0)]],
                    device const half* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant uint& rows [[buffer(4)]],
                    constant uint& cols [[buffer(5)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group * ROWS_PER_GROUP + simd;
  if (row >= rows) return;
  const uint blocks = cols / 32;
  device const uint4* q = qs + (ulong)row * blocks;
  device const half* s = scales + (ulong)row * blocks;
  device const float4* x4 = (device const float4*)x;
  float acc = 0.0f;
  for (uint b = lane; b < blocks; b += 32) {
    float4 xv[8];
    for (uint k = 0; k < 8; k++) xv[k] = x4[b * 8 + k];
    acc += q4_block_dot(q[b], xv) * float(s[b]);
  }
  acc = simd_sum(acc);
  if (lane == 0) y[row] = acc;
}

// gemm_q8 for Q4 weights: GEMM_ROWS rows by GEMM_TOKENS tokens per SIMD
// group, each (row, token) in gemv_q4's arithmetic order.
kernel void gemm_q4(device const uint4* qs [[buffer(0)]],
                    device const half* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant GemmParams& p [[buffer(4)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (group.x * ROWS_PER_GROUP + simd) * GEMM_ROWS;
  if (row0 >= p.rows) return;
  const uint rn = min(GEMM_ROWS, p.rows - row0);
  const uint t0 = group.y * GEMM_TOKENS;
  const uint tn = min(GEMM_TOKENS, p.n - t0);
  const uint blocks = p.cols / 32;
  const uint cols4 = p.cols / 4;
  device const uint4* q = qs + (ulong)row0 * blocks;
  device const half* s = scales + (ulong)row0 * blocks;
  device const float4* x4 = (device const float4*)x + (ulong)t0 * cols4;
  float acc[GEMM_ROWS][GEMM_TOKENS];
  for (uint r = 0; r < GEMM_ROWS; r++) {
    for (uint t = 0; t < GEMM_TOKENS; t++) acc[r][t] = 0.0f;
  }
  for (uint b = lane; b < blocks; b += 32) {
    uint4 w[GEMM_ROWS];
    float scale[GEMM_ROWS];
    for (uint r = 0; r < GEMM_ROWS; r++) {
      if (r >= rn) break;
      w[r] = q[(ulong)r * blocks + b];
      scale[r] = float(s[(ulong)r * blocks + b]);
    }
    for (uint t = 0; t < GEMM_TOKENS; t++) {
      if (t >= tn) break;
      device const float4* xt = x4 + (ulong)t * cols4 + b * 8;
      float4 xv[8];
      for (uint k = 0; k < 8; k++) xv[k] = xt[k];
      for (uint r = 0; r < GEMM_ROWS; r++) {
        if (r >= rn) break;
        acc[r][t] += q4_block_dot(w[r], xv) * scale[r];
      }
    }
  }
  for (uint r = 0; r < rn; r++) {
    for (uint t = 0; t < tn; t++) {
      const float v = simd_sum(acc[r][t]);
      if (lane == 0) y[(ulong)(t0 + t) * p.rows + row0 + r] = v;
    }
  }
}

// Decoding (one token) with R rows per SIMD group: lane l still handles
// blocks l, l + 32, ... of each of its rows, block by block in gemv's
// order, and each row's lanes are summed by simd_sum as there, so every y
// equals gemv's bit for bit. The lane loads each input block once for its R
// rows and the dispatch starts 1/R of the threads, which is where the time
// of a product this small goes. A threadgroup is DECODE_GROUP_ROWS rows;
// `rows` must be a multiple of R.
constant uint DECODE_GROUP_ROWS = 16;

template <uint R>
static inline void gemv_q8_rows(device const char* qs, device const float* scales,
                                device const float* x, device float* y, uint rows, uint cols,
                                uint group, uint simd, uint lane) {
  const uint row0 = group * DECODE_GROUP_ROWS + simd * R;
  if (row0 >= rows) return;
  const uint blocks = cols / 32;
  const uint cols4 = cols / 4;
  device const char4* q4 = (device const char4*)(qs + (ulong)row0 * cols);
  device const float4* x4 = (device const float4*)x;
  device const float* s = scales + (ulong)row0 * blocks;
  float acc[R];
  for (uint r = 0; r < R; r++) acc[r] = 0.0f;
  for (uint b = lane; b < blocks; b += 32) {
    float4 xv[8];
    for (uint k = 0; k < 8; k++) xv[k] = x4[b * 8 + k];
    for (uint r = 0; r < R; r++) {
      float sum = 0.0f;
      for (uint k = 0; k < 8; k++) sum += dot(float4(q4[r * cols4 + b * 8 + k]), xv[k]);
      acc[r] += sum * s[r * blocks + b];
    }
  }
  for (uint r = 0; r < R; r++) {
    const float v = simd_sum(acc[r]);
    if (lane == 0) y[row0 + r] = v;
  }
}

template <uint R>
static inline void gemv_q4_rows(device const uint4* qs, device const half* scales,
                                device const float* x, device float* y, uint rows, uint cols,
                                uint group, uint simd, uint lane) {
  const uint row0 = group * DECODE_GROUP_ROWS + simd * R;
  if (row0 >= rows) return;
  const uint blocks = cols / 32;
  device const uint4* q = qs + (ulong)row0 * blocks;
  device const half* s = scales + (ulong)row0 * blocks;
  device const float4* x4 = (device const float4*)x;
  float acc[R];
  for (uint r = 0; r < R; r++) acc[r] = 0.0f;
  for (uint b = lane; b < blocks; b += 32) {
    float4 xv[8];
    for (uint k = 0; k < 8; k++) xv[k] = x4[b * 8 + k];
    for (uint r = 0; r < R; r++) {
      acc[r] += q4_block_dot(q[r * blocks + b], xv) * float(s[r * blocks + b]);
    }
  }
  for (uint r = 0; r < R; r++) {
    const float v = simd_sum(acc[r]);
    if (lane == 0) y[row0 + r] = v;
  }
}

#define DECODE_GEMV(NAME, ROWS_FN, QS, SCALES)                          \
  kernel void NAME(device const QS* qs [[buffer(0)]],                   \
                   device const SCALES* scales [[buffer(1)]],           \
                   device const float* x [[buffer(2)]],                 \
                   device float* y [[buffer(3)]],                       \
                   constant uint& rows [[buffer(4)]],                   \
                   constant uint& cols [[buffer(5)]],                   \
                   uint group [[threadgroup_position_in_grid]],         \
                   uint simd [[simdgroup_index_in_threadgroup]],        \
                   uint lane [[thread_index_in_simdgroup]]) {           \
    ROWS_FN(qs, scales, x, y, rows, cols, group, simd, lane);           \
  }

DECODE_GEMV(gemv_q8_r2, gemv_q8_rows<2>, char, float)
DECODE_GEMV(gemv_q8_r4, gemv_q8_rows<4>, char, float)
DECODE_GEMV(gemv_q4_r2, gemv_q4_rows<2>, uint4, half)
DECODE_GEMV(gemv_q4_r4, gemv_q4_rows<4>, uint4, half)

// Weights 8g..8g+7 of a block of 32, dequantized; `at` counts blocks.
static inline float2x4 weights8(device const char* qs, device const float* scales, uint at,
                                ushort g) {
  device const char4* q = (device const char4*)(qs + (ulong)at * 32 + g * 8);
  const float d = scales[at];
  return float2x4(float4(q[0]) * d, float4(q[1]) * d);
}

static inline float2x4 weights8(device const uchar4* qs, device const half* scales, uint at,
                                ushort g) {
  device const uchar4* q = qs + (ulong)at * 4 + (g & 1) * 2;
  const uchar shift = uchar((g >> 1) * 4);  // weights 16..31 are the high nibbles
  const float d = float(scales[at]);
  return float2x4((float4((q[0] >> shift) & 15) - 8.0f) * d,
                  (float4((q[1] >> shift) & 15) - 8.0f) * d);
}

// Y = X W^T for n tokens on SIMD-group matrices, several times faster than
// gemm_q8 and gemm_q4. A threadgroup owns 8 * RB * SR rows by 8 * TB * ST
// tokens, and each of its SR * ST SIMD groups RB x TB of the 8x8 products.
// For every block of 32 columns the threads together dequantize the rows'
// weights and copy the tokens' inputs into threadgroup memory, so each
// weight is decoded once for all of the tokens.
//
// Every (row, token) adds up its columns 8 at a time from the first to the
// last, in every shape of tile and at every place in one, and what lies
// past the last row or token counts as zero. So a token's result does not
// depend on the chunk it came in. It is not gemv's to the last bit, which
// adds the columns up in another order; gemm_q8 and gemm_q4 are.
//
// The 16-bit indices, the pointers that step from product to product and the
// layout that puts a SIMD group's tiles side by side are a fifth of the
// speed on an M2 Max. Holding the tiles in half gained nothing more.
template <typename QS, typename SCALE, ushort RB, ushort TB, ushort SR, ushort ST>
kernel void gemm_tiles(device const QS* qs [[buffer(0)]],
                       device const SCALE* scales [[buffer(1)]],
                       device const float* x [[buffer(2)]],
                       device float* y [[buffer(3)]],
                       constant GemmParams& p [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort simd [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort THREADS = 32 * SR * ST;
  constexpr ushort ROWS = 8 * RB * SR, TOKENS = 8 * TB * ST;
  // The threads fill in 8 values at a time, 4 such pieces per row or token.
  constexpr ushort ROW_TRIPS = (ROWS * 4 + THREADS - 1) / THREADS;
  constexpr ushort TOKEN_TRIPS = (TOKENS * 4 + THREADS - 1) / THREADS;
  threadgroup float weights[ROWS * 32];   // 8x8 tiles [column / 8][row / 8], of W^T
  threadgroup float inputs[TOKENS * 32];  // 8x8 tiles [column / 8][token / 8]
  const uint row0 = group.x * ROWS, t0 = group.y * TOKENS;
  const uint rows = p.rows, cols = p.cols, n = p.n;
  const uint blocks = cols / 32;
  const ushort firstRow = simd % SR * RB, firstToken = simd / SR * TB;  // in tiles
  simdgroup_float8x8 acc[TB * RB];
  for (ushort i = 0; i < TB * RB; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint b = 0; b < blocks; b++) {
    for (ushort i = 0; i < ROW_TRIPS; i++) {
      const ushort piece = tid + i * THREADS, r = piece / 4, g = piece % 4;
      if (r >= ROWS) break;
      float2x4 w = float2x4(0.0f);
      if (row0 + r < rows) w = weights8(qs, scales, (row0 + r) * blocks + b, g);
      threadgroup float* out = weights + (g * (ROWS / 8) + r / 8) * 64 + r % 8;
      for (ushort k = 0; k < 8; k++) out[k * 8] = w[k / 4][k % 4];
    }
    for (ushort i = 0; i < TOKEN_TRIPS; i++) {
      const ushort piece = tid + i * THREADS, t = piece / 4, g = piece % 4;
      if (t >= TOKENS) break;
      float2x4 v = float2x4(0.0f);
      if (t0 + t < n) {
        v = *(device const float2x4*)(x + (ulong)(t0 + t) * cols + b * 32 + g * 8);
      }
      *(threadgroup float2x4*)(inputs + (g * (TOKENS / 8) + t / 8) * 64 + t % 8 * 8) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* wp = weights + firstRow * 64;
    threadgroup const float* vp = inputs + firstToken * 64;
    for (ushort g = 0; g < 4; g++) {
      simdgroup_float8x8 w[RB], v[TB];
      for (ushort j = 0; j < RB; j++) simdgroup_load(w[j], wp + j * 64, 8);
      for (ushort i = 0; i < TB; i++) simdgroup_load(v[i], vp + i * 64, 8);
      for (ushort i = 0; i < TB * RB; i++) {
        simdgroup_multiply_accumulate(acc[i], v[i / RB], w[i % RB], acc[i]);
      }
      wp += ROWS * 8;
      vp += TOKENS * 8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* scratch = weights + simd * 64;  // the weights are done with
  for (ushort i = 0; i < TB * RB; i++) {
    const uint t = t0 + (firstToken + i / RB) * 8, r = row0 + (firstRow + i % RB) * 8;
    if (t >= n || r >= rows) continue;
    device float* out = y + (ulong)t * rows + r;
    if (t + 8 <= n && r + 8 <= rows) {
      simdgroup_store(acc[i], out, rows);
      continue;
    }
    // A tile over the edge: only its real rows and tokens.
    simdgroup_store(acc[i], scratch, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = lane; e < 64; e += 32) {
      if (t + e / 8 < n && r + e % 8 < rows) out[(ulong)(e / 8) * rows + e % 8] = scratch[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// kGemmTiles in the host code lists the same shapes.
#define GEMM_TILES(NAME, QS, SCALE, RB, TB, SR, ST)                           \
  typedef decltype(gemm_tiles<QS, SCALE, RB, TB, SR, ST>) NAME##_t;           \
  template [[host_name(#NAME)]] kernel NAME##_t gemm_tiles<QS, SCALE, RB, TB, SR, ST>;

GEMM_TILES(gemm_q8_32x8, char, float, 1, 1, 4, 1)
GEMM_TILES(gemm_q8_32x32, char, float, 2, 2, 2, 2)
GEMM_TILES(gemm_q8_64x64, char, float, 4, 2, 2, 4)
GEMM_TILES(gemm_q4_32x8, uchar4, half, 1, 1, 4, 1)
GEMM_TILES(gemm_q4_32x32, uchar4, half, 2, 2, 2, 2)
GEMM_TILES(gemm_q4_64x64, uchar4, half, 4, 2, 2, 4)

// Y = X W^T for float32 weights (cols a multiple of 4): fallback for small
// chunks, cols not divisible by 32, or GPUs without SIMD-group matrices.
kernel void gemm_f32(device const float* w [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant GemmParams& p [[buffer(3)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (group.x * ROWS_PER_GROUP + simd) * GEMM_ROWS;
  if (row0 >= p.rows) return;
  const uint rn = min(GEMM_ROWS, p.rows - row0);
  const uint t0 = group.y * GEMM_TOKENS;
  const uint tn = min(GEMM_TOKENS, p.n - t0);
  const uint cols4 = p.cols / 4;
  device const float4* w4 = (device const float4*)w + (ulong)row0 * cols4;
  device const float4* x4 = (device const float4*)x + (ulong)t0 * cols4;
  float acc[GEMM_ROWS][GEMM_TOKENS];
  for (uint r = 0; r < GEMM_ROWS; r++) {
    for (uint t = 0; t < GEMM_TOKENS; t++) acc[r][t] = 0.0f;
  }
  for (uint c = lane; c < cols4; c += 32) {
    float4 wv[GEMM_ROWS];
    for (uint r = 0; r < GEMM_ROWS; r++) {
      if (r >= rn) break;
      wv[r] = w4[(ulong)r * cols4 + c];
    }
    for (uint t = 0; t < GEMM_TOKENS; t++) {
      if (t >= tn) break;
      const float4 xv = x4[(ulong)t * cols4 + c];
      for (uint r = 0; r < GEMM_ROWS; r++) {
        if (r >= rn) break;
        acc[r][t] += dot(wv[r], xv);
      }
    }
  }
  for (uint r = 0; r < rn; r++) {
    for (uint t = 0; t < tn; t++) {
      const float v = simd_sum(acc[r][t]);
      if (lane == 0) y[(ulong)(t0 + t) * p.rows + row0 + r] = v;
    }
  }
}

// Y = X W^T for float32 weights (cols a multiple of 32) on Apple7+ SIMD-group
// matrices, using the same tile shapes as gemm_tiles.
template <ushort RB, ushort TB, ushort SR, ushort ST>
kernel void gemm_f32_tiles(device const float* w_in [[buffer(0)]],
                           device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant GemmParams& p [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort simd [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort THREADS = 32 * SR * ST;
  constexpr ushort ROWS = 8 * RB * SR, TOKENS = 8 * TB * ST;
  constexpr ushort ROW_TRIPS = (ROWS * 4 + THREADS - 1) / THREADS;
  constexpr ushort TOKEN_TRIPS = (TOKENS * 4 + THREADS - 1) / THREADS;
  threadgroup float weights[ROWS * 32];
  threadgroup float inputs[TOKENS * 32];
  const uint row0 = group.x * ROWS, t0 = group.y * TOKENS;
  const uint rows = p.rows, cols = p.cols, n = p.n;
  const uint blocks = cols / 32;
  const ushort firstRow = simd % SR * RB, firstToken = simd / SR * TB;
  simdgroup_float8x8 acc[TB * RB];
  for (ushort i = 0; i < TB * RB; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint b = 0; b < blocks; b++) {
    for (ushort i = 0; i < ROW_TRIPS; i++) {
      const ushort piece = tid + i * THREADS, r = piece / 4, g = piece % 4;
      if (r >= ROWS) break;
      float2x4 w = float2x4(0.0f);
      if (row0 + r < rows) {
        w = *(device const float2x4*)(w_in + (ulong)(row0 + r) * cols + b * 32 + g * 8);
      }
      threadgroup float* out = weights + (g * (ROWS / 8) + r / 8) * 64 + r % 8;
      for (ushort k = 0; k < 8; k++) out[k * 8] = w[k / 4][k % 4];
    }
    for (ushort i = 0; i < TOKEN_TRIPS; i++) {
      const ushort piece = tid + i * THREADS, t = piece / 4, g = piece % 4;
      if (t >= TOKENS) break;
      float2x4 v = float2x4(0.0f);
      if (t0 + t < n) {
        v = *(device const float2x4*)(x + (ulong)(t0 + t) * cols + b * 32 + g * 8);
      }
      *(threadgroup float2x4*)(inputs + (g * (TOKENS / 8) + t / 8) * 64 + t % 8 * 8) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* wp = weights + firstRow * 64;
    threadgroup const float* vp = inputs + firstToken * 64;
    for (ushort g = 0; g < 4; g++) {
      simdgroup_float8x8 w[RB], v[TB];
      for (ushort j = 0; j < RB; j++) simdgroup_load(w[j], wp + j * 64, 8);
      for (ushort i = 0; i < TB; i++) simdgroup_load(v[i], vp + i * 64, 8);
      for (ushort i = 0; i < TB * RB; i++) {
        simdgroup_multiply_accumulate(acc[i], v[i / RB], w[i % RB], acc[i]);
      }
      wp += ROWS * 8;
      vp += TOKENS * 8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* scratch = weights + simd * 64;
  for (ushort i = 0; i < TB * RB; i++) {
    const uint t = t0 + (firstToken + i / RB) * 8, r = row0 + (firstRow + i % RB) * 8;
    const bool in_bounds = t < n && r < rows;
    const bool full = in_bounds && t + 8 <= n && r + 8 <= rows;
    const bool edge = in_bounds && !full;
    device float* out = y + (ulong)t * rows + r;
    if (full) {
      simdgroup_store(acc[i], out, rows);
    } else if (edge) {
      simdgroup_store(acc[i], scratch, 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (edge) {
      for (ushort e = lane; e < 64; e += 32) {
        if (t + e / 8 < n && r + e % 8 < rows) out[(ulong)(e / 8) * rows + e % 8] = scratch[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define GEMM_F32_TILES(NAME, RB, TB, SR, ST)                           \
  typedef decltype(gemm_f32_tiles<RB, TB, SR, ST>) NAME##_t;           \
  template [[host_name(#NAME)]] kernel NAME##_t gemm_f32_tiles<RB, TB, SR, ST>;

GEMM_F32_TILES(gemm_f32_32x8, 1, 1, 4, 1)
GEMM_F32_TILES(gemm_f32_32x32, 2, 2, 2, 2)
GEMM_F32_TILES(gemm_f32_64x64, 4, 2, 2, 4)

// The smallest possible dispatch, for measuring a round trip.
kernel void touch(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  if (i == 0) y[0] += 1.0f;
}

// Sum of v over the threadgroup, returned to every thread. `scratch` holds
// one float per SIMD group.
static float group_sum(float v, threadgroup float* scratch, uint simd, uint lane,
                       uint simds) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simd] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < simds; s++) total += scratch[s];
  return total;
}

struct NormParams {
  uint cols;
  float eps;
  uint accumulate;
};

// RMSNorm, one threadgroup per row of `cols` values: w * (x * r), with
// x * r rounded first as in the reference. With `accumulate` the result is
// added into out instead of stored (a post-norm added to the residual).
kernel void rms_norm(device const float* x [[buffer(0)]],
                     device const float* w [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     constant NormParams& p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint threads [[threads_per_threadgroup]],
                     uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  device const float* xr = x + (ulong)row * p.cols;
  device float* yr = out + (ulong)row * p.cols;
  float sum = 0.0f;
  for (uint j = tid; j < p.cols; j += threads) sum += xr[j] * xr[j];
  sum = group_sum(sum, scratch, simd, lane, (threads + 31) / 32);
  const float r = 1.0f / sqrt(sum / p.cols + p.eps);
  for (uint j = tid; j < p.cols; j += threads) {
    const float v = w[j] * (xr[j] * r);
    yr[j] = p.accumulate ? yr[j] + v : v;
  }
}

struct HeadParams {
  uint hd;
  float eps;
  uint x_stride;     // floats from one token's heads to the next
  uint rope_stride;  // floats from one token's RoPE tables to the next
};

// Per (head, token) (one threadgroup of hd / 2 threads each): RMSNorm over
// head_dim with weight w, then the half-split RoPE rotation, dimension j
// pairing with j + hd / 2, from the token's tables [cos(hd / 2), sin(hd / 2)].
kernel void head_norm_rope(device float* x [[buffer(0)]],
                           device const float* w [[buffer(1)]],
                           device const float* rope [[buffer(2)]],
                           constant HeadParams& p [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint j [[thread_index_in_threadgroup]],
                           uint2 size [[threads_per_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  const uint pair = p.hd / 2;
  device float* xh = x + (ulong)group.y * p.x_stride + (ulong)group.x * p.hd;
  device const float* table = rope + (ulong)group.y * p.rope_stride;
  const float x1 = xh[j], x2 = xh[j + pair];
  float n1 = x1, n2 = x2;
  if (p.eps >= 0.0f) {
    const float sum = group_sum(x1 * x1 + x2 * x2, scratch, simd, lane, (size.x + 31) / 32);
    const float r = 1.0f / sqrt(sum / p.hd + p.eps);
    n1 = w[j] * (x1 * r);
    n2 = w[j + pair] * (x2 * r);
  }
  const float c = table[j], s = table[pair + j];
  xh[j] = n1 * c - n2 * s;
  xh[j + pair] = n2 * c + n1 * s;
}

constant uint MAX_CONV_K = 16;

struct ConvParams {
  uint width;
  uint k;  // at most MAX_CONV_K
  uint n;
};

// The gated short convolution over n tokens, one thread per channel walking
// the tokens in order: z = B * X, a causal depthwise conv of the last k
// values of z (kernel column k - 1 weighting the newest), y = C * conv. The
// k - 1 previous z values come from the history (rows oldest first), which
// is left holding the last k - 1. bcx rows hold B, C, X of in_proj.
kernel void conv(device const float* bcx [[buffer(0)]],
                 device const float* weight [[buffer(1)]],
                 device float* history [[buffer(2)]],
                 device float* y [[buffer(3)]],
                 constant ConvParams& p [[buffer(4)]],
                 uint ch [[thread_position_in_grid]]) {
  if (ch >= p.width) return;
  const uint w = p.width, k = p.k;
  device const float* kw = weight + (ulong)ch * k;
  float past[MAX_CONV_K];
  for (uint r = 0; r + 1 < k; r++) past[r] = history[r * w + ch];
  for (uint t = 0; t < p.n; t++) {
    device const float* row = bcx + (ulong)t * 3 * w;
    const float z = row[ch] * row[2 * w + ch];
    float acc = kw[k - 1] * z;
    for (uint s = 1; s < k; s++) acc += kw[k - 1 - s] * past[k - 1 - s];
    y[(ulong)t * w + ch] = row[w + ch] * acc;
    for (uint r = 0; r + 2 < k; r++) past[r] = past[r + 1];
    past[k - 2] = z;
  }
  for (uint r = 0; r + 1 < k; r++) history[r * w + ch] = past[r];
}

struct VisionConvParams {
  uint height, width, channels, k;
};

// 2D gated depthwise spatial convolution for LFM3-VL vision layers:
// bc holds [n, 3 * channels] (B, C, X per token), weight holds
// [channels, k, k], tokens maps raster position (y * width + x) to token
// index, and out receives [n, channels].
kernel void vision_conv(device const float* bc [[buffer(0)]],
                        device const float* weight [[buffer(1)]],
                        device const uint* tokens [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        constant VisionConvParams& p [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint pos = gid.y;
  const uint h = p.channels;
  if (c >= h || pos >= p.height * p.width) return;
  const int y = (int)(pos / p.width);
  const int x = (int)(pos % p.width);
  const int k = (int)p.k;
  const int half_k = k / 2;
  const int gh = (int)p.height;
  const int gw = (int)p.width;
  device const float* kw = weight + (ulong)c * (ulong)(k * k);
  float sum = 0.0f;
  for (int ky = 0; ky < k; ky++) {
    const int row = y + ky - half_k;
    if (row < 0 || row >= gh) continue;
    for (int kx = 0; kx < k; kx++) {
      const int col = x + kx - half_k;
      if (col < 0 || col >= gw) continue;
      const uint src = tokens[row * gw + col];
      device const float* in_row = bc + (ulong)src * 3 * h;
      const float gated = in_row[c] * in_row[2 * h + c];
      sum += gated * kw[ky * k + kx];
    }
  }
  const uint t = tokens[pos];
  out[(ulong)t * h + c] = sum * bc[(ulong)t * 3 * h + h + c];
}

struct AudioConv2dParams {
  uint freq, time, nf, nt, channels, first, apply_silu;
};

// 3x3 stride-2 depthwise Conv2d for LFM3-Audio downsampling.
// When first != 0, x holds [freq, time]; otherwise [freq, time, channels].
// Output is written in [nf, nt, channels] order with optional SiLU.
kernel void audio_conv2d(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant AudioConv2dParams& p [[buffer(4)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  const uint idx = group.x * 256u + tid;
  const uint total = p.nf * p.channels;
  if (idx >= total) return;
  const uint f = idx / p.channels;
  const uint c = idx % p.channels;
  const uint t = group.y;
  const int sy0 = (int)(2u * f) - 1;
  const int st0 = (int)(2u * t) - 1;
  device const float* kw = w + (ulong)c * 9ul;
  float sum = 0.0f;
  for (int y = 0; y < 3; y++) {
    const int sy = sy0 + y;
    if (sy < 0 || sy >= (int)p.freq) continue;
    for (int z = 0; z < 3; z++) {
      const int st = st0 + z;
      if (st < 0 || st >= (int)p.time) continue;
      const ulong x_idx = p.first != 0u
          ? (ulong)sy * p.time + (ulong)st
          : ((ulong)sy * p.time + (ulong)st) * p.channels + c;
      sum += x[x_idx] * kw[y * 3 + z];
    }
  }
  float val = sum + bias[c];
  if (p.apply_silu != 0u) {
    val = val / (1.0f + exp(-val));
  }
  out[((ulong)f * p.nt + t) * p.channels + c] = val;
}

struct AudioBiasSiluParams {
  uint freq, time, channels, transpose;
};

// Per-channel bias + SiLU on [freq, time, channels], with optional transpose
// to [time, channels, freq] ready for pre_encode.out.
kernel void audio_bias_silu(device const float* x [[buffer(0)]],
                            device const float* bias [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant AudioBiasSiluParams& p [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const uint idx = group.x * 256u + tid;
  const uint total = p.freq * p.channels;
  if (idx >= total) return;
  const uint f = idx / p.channels;
  const uint c = idx % p.channels;
  const uint t = group.y;
  const ulong in_idx = ((ulong)f * p.time + t) * p.channels + c;
  float val = x[in_idx] + bias[c];
  val = val / (1.0f + exp(-val));
  const ulong out_idx = p.transpose != 0u
      ? ((ulong)t * p.channels + c) * p.freq + f
      : in_idx;
  out[out_idx] = val;
}

struct AttentionParams {
  uint position;  // of token 0 (or total keys when full != 0)
  uint window;    // 0: every earlier key; else the last `window` keys
  uint heads;
  uint hd;
  uint kv_dim;
  uint group;     // query heads per KV head
  float scale;
  uint gated;     // 0: no output gate (the gate buffer is not read)
  uint full;      // 0: causal attention; 1: bidirectional over `position` keys
  uint n;         // query tokens in this dispatch (used by attention_tiles)
};

// Causal attention of n tokens whose keys and values are already cached,
// one threadgroup per (head, token): scores against the keys the token may
// see (one SIMD group per key, lanes across head_dim), softmax, the
// weighted sum of values (one thread per dimension), and the per-head
// output gate sigmoid(gate) unless p.gated is 0. Scores live in threadgroup memory, which the
// host sizes for the last token's keys.
//
// A thread's time here is the latency of its loads, one key after another,
// so both loops over the keys take ATTENTION_KEYS of them per step: the
// loads go out together, and the arithmetic that follows is each key's own,
// in the order of the one-key loops that finish the job.
constant uint ATTENTION_KEYS = 8;
// T is the cache's element type: float, or half (attention_f16), widened
// to float as it is read.
template <typename T>
static void attention_body(device const float* q, device const T* keys,
                           device const T* values, device const float* gate,
                           device float* out, constant AttentionParams& p,
                           threadgroup float* scores, threadgroup float* scratch, uint2 group,
                           uint tid, uint2 size, uint simd, uint lane) {
  const uint threads = size.x;
  const uint head = group.x;
  const uint pos = p.position + group.y;
  const uint start =
      p.full ? 0 : (p.window > 0 && pos >= p.window ? pos - p.window + 1 : 0);
  const uint count = p.full ? p.position : (pos - start + 1);
  const ulong qo = ((ulong)group.y * p.heads + head) * p.hd;
  const uint simds = threads / 32;
  const uint kvo = head / p.group * p.hd;
  device const float4* q4 = (device const float4*)(q + qo);
  const uint hd4 = p.hd / 4;
  device const vec<T, 4>* k4 = (device const vec<T, 4>*)(keys + (ulong)start * p.kv_dim + kvo);
  const uint kv4 = p.kv_dim / 4;
  uint i = simd;
  for (; i + (ATTENTION_KEYS - 1) * simds < count; i += ATTENTION_KEYS * simds) {
    float d[ATTENTION_KEYS];
    for (uint j = 0; j < ATTENTION_KEYS; j++) d[j] = 0.0f;
    for (uint c = lane; c < hd4; c += 32) {
      const float4 qc = q4[c];
      for (uint j = 0; j < ATTENTION_KEYS; j++) {
        d[j] += dot(qc, float4(k4[(ulong)(i + j * simds) * kv4 + c]));
      }
    }
    for (uint j = 0; j < ATTENTION_KEYS; j++) {
      const float score = simd_sum(d[j]);
      if (lane == 0) scores[i + j * simds] = score * p.scale;
    }
  }
  for (; i < count; i += simds) {
    float d = 0.0f;
    for (uint c = lane; c < hd4; c += 32) d += dot(q4[c], float4(k4[(ulong)i * kv4 + c]));
    d = simd_sum(d);
    if (lane == 0) scores[i] = d * p.scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY;
  for (uint i = tid; i < count; i += threads) m = max(m, scores[i]);
  m = simd_max(m);
  if (lane == 0) scratch[simd] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = scratch[0];
  for (uint s = 1; s < simds; s++) m = max(m, scratch[s]);
  float sum = 0.0f;
  for (uint i = tid; i < count; i += threads) {
    const float e = exp(scores[i] - m);
    scores[i] = e;
    sum += e;
  }
  // group_sum's barriers also publish the exponentials written above.
  sum = group_sum(sum, scratch, simd, lane, simds);
  const float g = p.gated ? 1.0f / (1.0f + exp(-gate[group.y * p.heads + head])) : 1.0f;
  for (uint d = tid; d < p.hd; d += threads) {
    device const T* v = values + (ulong)start * p.kv_dim + kvo + d;
    float acc = 0.0f;
    uint i = 0;
    for (; i + ATTENTION_KEYS <= count; i += ATTENTION_KEYS) {
      float weight[ATTENTION_KEYS], value[ATTENTION_KEYS];
      for (uint j = 0; j < ATTENTION_KEYS; j++) {
        weight[j] = scores[i + j];
        value[j] = float(v[(ulong)(i + j) * p.kv_dim]);
      }
      for (uint j = 0; j < ATTENTION_KEYS; j++) acc += weight[j] * value[j];
    }
    for (; i < count; i++) acc += scores[i] * float(v[(ulong)i * p.kv_dim]);
    out[qo + d] = p.gated ? (acc / sum) * g : acc / sum;
  }
}

#define ATTENTION_KERNEL(name, T)                                                        \
  kernel void name(device const float* q [[buffer(0)]], device const T* keys [[buffer(1)]], \
                   device const T* values [[buffer(2)]], device const float* gate [[buffer(3)]], \
                   device float* out [[buffer(4)]], constant AttentionParams& p [[buffer(5)]], \
                   threadgroup float* scores [[threadgroup(0)]],                         \
                   uint2 group [[threadgroup_position_in_grid]],                         \
                   uint tid [[thread_index_in_threadgroup]],                             \
                   uint2 size [[threads_per_threadgroup]],                               \
                   uint simd [[simdgroup_index_in_threadgroup]],                         \
                   uint lane [[thread_index_in_simdgroup]]) {                            \
    threadgroup float scratch[32];                                                       \
    attention_body<T>(q, keys, values, gate, out, p, scores, scratch, group, tid, size, simd, \
                      lane);                                                             \
  }
ATTENTION_KERNEL(attention, float)
ATTENTION_KERNEL(attention_f16, half)

// The attention above for tokens whose keys do not all fit in threadgroup
// memory: it walks the keys in tiles of ATTENTION_TILE, scores each tile as
// the whole kernel does, and folds it into a running largest score, sum of
// exponentials and weighted sum of values (an online softmax), rescaling
// what came before whenever the largest score grows. A thread keeps the
// running sums of up to ATTENTION_DIMS dimensions, so head_dim may be at
// most ATTENTION_DIMS * threads. It sums in another order than the whole
// kernel, so the host uses it only past what the whole kernel can hold.
constant uint ATTENTION_TILE = 2048;
constant uint ATTENTION_DIMS = 4;
template <typename T>
static void attention_long_body(device const float* q, device const T* keys,
                                device const T* values, device const float* gate,
                                device float* out, constant AttentionParams& p,
                                threadgroup float* scores, threadgroup float* scratch,
                                uint2 group, uint tid, uint2 size, uint simd, uint lane) {
  const uint threads = size.x;
  const uint head = group.x;
  const uint pos = p.position + group.y;
  const uint start =
      p.full ? 0 : (p.window > 0 && pos >= p.window ? pos - p.window + 1 : 0);
  const uint count = p.full ? p.position : (pos - start + 1);
  const ulong qo = ((ulong)group.y * p.heads + head) * p.hd;
  const uint simds = threads / 32;
  const uint kvo = head / p.group * p.hd;
  device const float4* q4 = (device const float4*)(q + qo);
  const uint hd4 = p.hd / 4;
  const uint kv4 = p.kv_dim / 4;
  float m = -INFINITY, sum = 0.0f;
  float acc[ATTENTION_DIMS];
  for (uint k = 0; k < ATTENTION_DIMS; k++) acc[k] = 0.0f;
  for (uint lo = 0; lo < count; lo += ATTENTION_TILE) {
    const uint here = min(ATTENTION_TILE, count - lo);
    device const vec<T, 4>* k4 =
        (device const vec<T, 4>*)(keys + (ulong)(start + lo) * p.kv_dim + kvo);
    // The previous tile is done with the scores and with scratch.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = simd;
    for (; i + (ATTENTION_KEYS - 1) * simds < here; i += ATTENTION_KEYS * simds) {
      float d[ATTENTION_KEYS];
      for (uint j = 0; j < ATTENTION_KEYS; j++) d[j] = 0.0f;
      for (uint c = lane; c < hd4; c += 32) {
        const float4 qc = q4[c];
        for (uint j = 0; j < ATTENTION_KEYS; j++) {
          d[j] += dot(qc, float4(k4[(ulong)(i + j * simds) * kv4 + c]));
        }
      }
      for (uint j = 0; j < ATTENTION_KEYS; j++) {
        const float score = simd_sum(d[j]);
        if (lane == 0) scores[i + j * simds] = score * p.scale;
      }
    }
    for (; i < here; i += simds) {
      float d = 0.0f;
      for (uint c = lane; c < hd4; c += 32) d += dot(q4[c], float4(k4[(ulong)i * kv4 + c]));
      d = simd_sum(d);
      if (lane == 0) scores[i] = d * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = -INFINITY;
    for (uint i = tid; i < here; i += threads) tm = max(tm, scores[i]);
    tm = simd_max(tm);
    if (lane == 0) scratch[simd] = tm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tm = scratch[0];
    for (uint s = 1; s < simds; s++) tm = max(tm, scratch[s]);
    const float mn = max(m, tm);
    const float rescale = lo == 0 ? 0.0f : exp(m - mn);
    float ts = 0.0f;
    for (uint i = tid; i < here; i += threads) {
      const float e = exp(scores[i] - mn);
      scores[i] = e;
      ts += e;
    }
    // group_sum's barriers also publish the exponentials written above.
    ts = group_sum(ts, scratch, simd, lane, simds);
    sum = sum * rescale + ts;
    m = mn;
    for (uint k = 0; k < ATTENTION_DIMS; k++) {
      const uint d = tid + k * threads;
      if (d >= p.hd) break;
      device const T* v = values + (ulong)(start + lo) * p.kv_dim + kvo + d;
      float a = 0.0f;
      uint i = 0;
      for (; i + ATTENTION_KEYS <= here; i += ATTENTION_KEYS) {
        float weight[ATTENTION_KEYS], value[ATTENTION_KEYS];
        for (uint j = 0; j < ATTENTION_KEYS; j++) {
          weight[j] = scores[i + j];
          value[j] = float(v[(ulong)(i + j) * p.kv_dim]);
        }
        for (uint j = 0; j < ATTENTION_KEYS; j++) a += weight[j] * value[j];
      }
      for (; i < here; i++) a += scores[i] * float(v[(ulong)i * p.kv_dim]);
      acc[k] = acc[k] * rescale + a;
    }
  }
  const float g = p.gated ? 1.0f / (1.0f + exp(-gate[group.y * p.heads + head])) : 1.0f;
  for (uint k = 0; k < ATTENTION_DIMS; k++) {
    const uint d = tid + k * threads;
    if (d >= p.hd) break;
    out[qo + d] = p.gated ? (acc[k] / sum) * g : acc[k] / sum;
  }
}

#define ATTENTION_LONG_KERNEL(name, T)                                                   \
  kernel void name(device const float* q [[buffer(0)]], device const T* keys [[buffer(1)]], \
                   device const T* values [[buffer(2)]], device const float* gate [[buffer(3)]], \
                   device float* out [[buffer(4)]], constant AttentionParams& p [[buffer(5)]], \
                   uint2 group [[threadgroup_position_in_grid]],                         \
                   uint tid [[thread_index_in_threadgroup]],                             \
                   uint2 size [[threads_per_threadgroup]],                               \
                   uint simd [[simdgroup_index_in_threadgroup]],                         \
                   uint lane [[thread_index_in_simdgroup]]) {                            \
    threadgroup float scores[ATTENTION_TILE];                                            \
    threadgroup float scratch[32];                                                       \
    attention_long_body<T>(q, keys, values, gate, out, p, scores, scratch, group, tid, size, \
                           simd, lane);                                                  \
  }
ATTENTION_LONG_KERNEL(attention_long, float)
ATTENTION_LONG_KERNEL(attention_long_f16, half)

// FlashAttention-style tiled attention (causal or bidirectional, float or
// half KV cache, optional sliding window and per-head output gate) on
// Apple7+ GPUs. Each threadgroup handles 32 queries of one head (4 SIMD
// groups x 8 queries), walking keys and values in tiles of 32 and keeping
// Q and the running output in registers.
template <typename T, ushort HD>
kernel void attention_tiles(device const float* q [[buffer(0)]],
                            device const T* keys [[buffer(1)]],
                            device const T* values [[buffer(2)]],
                            device const float* gate [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            constant AttentionParams& p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],
                            ushort simd [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr ushort STRIDE = HD + 4;
  constexpr ushort VECS = HD / 4;
  constexpr ushort TRIPS = 32 * VECS / 128;
  constexpr ushort D_TILES = HD / 8;
  constexpr ushort D_CHUNKS = HD / 32;
  threadgroup float kv_tile[32 * STRIDE];
  threadgroup float s_tile[4 * 256];
  const uint head = group.x;
  const uint n = p.n;
  const uint q0 = group.y * 32;
  const uint kvo = head / p.group * HD;
  const ulong q_stride = (ulong)p.heads * HD;
  const ulong kv_stride = (ulong)p.kv_dim;
  const ushort row = lane / 4;
  const ushort col_base = (lane % 4) * 8;
  const uint my_q = q0 + simd * 8 + row;
  const uint my_pos = p.position + my_q;
  const uint q_start =
      p.full ? 0u : (p.window > 0u && my_pos >= p.window ? my_pos - p.window + 1u : 0u);
  const uint q_end = p.full ? n : (my_pos + 1u);

  const uint q_last = min(q0 + 31u, n - 1u);
  const uint first_pos = p.position + q0;
  const uint k_begin =
      p.full ? 0u : (p.window > 0u && first_pos >= p.window ? first_pos - p.window + 1u : 0u);
  const uint k_end = p.full ? n : (p.position + q_last + 1u);

  // Load 32 pre-scaled Q rows into kv_tile, then into SIMD-group matrices.
  for (ushort i = 0; i < TRIPS; i++) {
    const ushort idx = tid + i * 128;
    const ushort r = idx / VECS;
    const ushort c4 = idx % VECS;
    float4 v = float4(0.0f);
    if (q0 + r < n) {
      v = *(device const float4*)(q + (ulong)(q0 + r) * q_stride + (ulong)head * HD + c4 * 4) *
          p.scale;
    }
    *(threadgroup float4*)(kv_tile + r * STRIDE + c4 * 4) = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 q_reg[D_TILES];
  for (ushort d = 0; d < D_TILES; d++) {
    simdgroup_load(q_reg[d], kv_tile + simd * 8 * STRIDE + d * 8, STRIDE);
  }
  float m = -INFINITY;
  float sum = 0.0f;
  float o_acc[HD / 4];
  for (ushort i = 0; i < HD / 4; i++) o_acc[i] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* my_s = s_tile + simd * 256;
  for (uint lo = k_begin; lo < k_end; lo += 32u) {
    const uint here = min(32u, k_end - lo);
    for (ushort i = 0; i < TRIPS; i++) {
      const ushort idx = tid + i * 128;
      const ushort r = idx / VECS;
      const ushort c4 = idx % VECS;
      float4 v = float4(0.0f);
      if (r < here) {
        v = float4(*(device const vec<T, 4>*)(keys + (ulong)(lo + r) * kv_stride + kvo + c4 * 4));
      }
      *(threadgroup float4*)(kv_tile + r * STRIDE + c4 * 4) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = Q * K^T (8 x 32 per SIMD group).
    simdgroup_float8x8 s_reg[4];
    for (ushort kb = 0; kb < 4; kb++) {
      s_reg[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (ushort d = 0; d < D_TILES; d++) {
      for (ushort kb = 0; kb < 4; kb++) {
        simdgroup_float8x8 kt;
        simdgroup_load(kt, kv_tile + kb * 8 * STRIDE + d * 8, STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_reg[kb], q_reg[d], kt, s_reg[kb]);
      }
    }
    for (ushort kb = 0; kb < 4; kb++) {
      simdgroup_store(s_reg[kb], my_s + kb * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load V into kv_tile while running online softmax in-place on my_s.
    for (ushort i = 0; i < TRIPS; i++) {
      const ushort idx = tid + i * 128;
      const ushort r = idx / VECS;
      const ushort c4 = idx % VECS;
      float4 v = float4(0.0f);
      if (r < here) {
        v = float4(*(device const vec<T, 4>*)(values + (ulong)(lo + r) * kv_stride + kvo + c4 * 4));
      }
      *(threadgroup float4*)(kv_tile + r * STRIDE + c4 * 4) = v;
    }

    threadgroup float* s_row = my_s + row * 32 + col_base;
    float s_val[8];
    float tm = -INFINITY;
    for (ushort j = 0; j < 8; j++) {
      const uint key_idx = lo + col_base + j;
      const bool ok =
          (my_q < n) && (col_base + j < here) && (key_idx >= q_start) && (key_idx < q_end);
      const float v = ok ? s_row[j] : -INFINITY;
      s_val[j] = v;
      tm = max(tm, v);
    }
    tm = max(tm, simd_shuffle_xor(tm, 1));
    tm = max(tm, simd_shuffle_xor(tm, 2));
    const bool has_any = tm > -INFINITY;
    const float mn = max(m, tm);
    const float rescale = (m == -INFINITY) ? 0.0f : (has_any ? exp(m - mn) : 1.0f);
    float ts = 0.0f;
    for (ushort j = 0; j < 8; j++) {
      const uint key_idx = lo + col_base + j;
      const bool ok =
          (my_q < n) && (col_base + j < here) && (key_idx >= q_start) && (key_idx < q_end);
      const float e = ok ? exp(s_val[j] - mn) : 0.0f;
      s_row[j] = e;
      ts += e;
    }
    ts += simd_shuffle_xor(ts, 1);
    ts += simd_shuffle_xor(ts, 2);
    sum = sum * rescale + ts;
    m = mn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // P * V in 32-column chunks, accumulating into per-lane registers.
    simdgroup_float8x8 p_reg[4];
    for (ushort kb = 0; kb < 4; kb++) {
      simdgroup_load(p_reg[kb], my_s + kb * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort dc = 0; dc < D_CHUNKS; dc++) {
      simdgroup_float8x8 pv[4];
      for (ushort j = 0; j < 4; j++) {
        pv[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      for (ushort kb = 0; kb < 4; kb++) {
        for (ushort j = 0; j < 4; j++) {
          simdgroup_float8x8 vb;
          simdgroup_load(vb, kv_tile + kb * 8 * STRIDE + dc * 32 + j * 8, STRIDE);
          simdgroup_multiply_accumulate(pv[j], p_reg[kb], vb, pv[j]);
        }
      }
      for (ushort j = 0; j < 4; j++) {
        simdgroup_store(pv[j], my_s + j * 8, 32);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup const float* pv_row = my_s + row * 32 + col_base;
      for (ushort j = 0; j < 8; j++) {
        o_acc[dc * 8 + j] = o_acc[dc * 8 + j] * rescale + pv_row[j];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (my_q < n) {
    const float gain =
        p.gated ? 1.0f / (1.0f + exp(-gate[(ulong)my_q * p.heads + head])) : 1.0f;
    const float scale_out = gain / sum;
    device float* dst = out + (ulong)my_q * q_stride + (ulong)head * HD;
    for (ushort dc = 0; dc < D_CHUNKS; dc++) {
      const float4 a = float4(o_acc[dc * 8], o_acc[dc * 8 + 1], o_acc[dc * 8 + 2],
                              o_acc[dc * 8 + 3]) *
                       scale_out;
      const float4 b = float4(o_acc[dc * 8 + 4], o_acc[dc * 8 + 5], o_acc[dc * 8 + 6],
                              o_acc[dc * 8 + 7]) *
                       scale_out;
      *(device float4*)(dst + dc * 32 + col_base) = a;
      *(device float4*)(dst + dc * 32 + col_base + 4) = b;
    }
  }
}

#define ATTENTION_TILES(NAME, T, HD)                                       \
  typedef decltype(attention_tiles<T, HD>) NAME##_t;                       \
  template [[host_name(#NAME)]] kernel NAME##_t attention_tiles<T, HD>;

ATTENTION_TILES(attention_tiles_f32_64, float, 64)
ATTENTION_TILES(attention_tiles_f32_128, float, 128)
ATTENTION_TILES(attention_tiles_f16_128, half, 128)

struct AttentionSplitParams {
  uint position;  // of token 0
  uint window;    // 0: every earlier key; else the last `window` keys
  uint heads;
  uint hd;
  uint kv_dim;
  uint group;     // query heads per KV head, at most SPLIT_GROUP
  float scale;
  uint gated;     // 0: no output gate (the gate buffer is not read)
  uint block;     // keys per block
  uint blocks;    // blocks per (token, head) in the partials buffer
};

// The attention above gives a token one threadgroup per query head, and its
// threads walk every key in turn: a decoded token far into a conversation
// keeps a handful of threadgroups busy for a long time while the rest of
// the GPU idles, and the two query heads of a KV head each read it.
// attention_split instead gives each (KV head, block of keys, token) a
// threadgroup that scores the block against every query head of the group,
// reading each key and value once, and leaves per block and query head the
// unnormalized weighted sum of values, the block's largest score and the
// sum of its exponentials:
//   partials[((t * heads + h) * blocks + b) * (hd + 2) + ...]
//     [0, hd): sum of exp(score - max) * value; hd: max; hd + 1: sum
// attention_merge then rescales the blocks to the largest score over all
// of them (the usual flash-decoding merge) and applies the gate.
constant uint SPLIT_GROUP = 8;
constant uint SPLIT_KEYS = 4;
template <typename T>
static void attention_split_body(device const float* q, device const T* keys,
                                 device const T* values, device float* partials,
                                 constant AttentionSplitParams& p, threadgroup float* scores,
                                 threadgroup float* stats, uint3 tg, uint tid, uint3 size,
                                 uint simd, uint lane) {
  const uint threads = size.x;
  const uint simds = threads / 32;
  const uint kvh = tg.x, b = tg.y, t = tg.z;
  const uint g = p.group;
  const uint pos = p.position + t;
  const uint start = p.window > 0 && pos >= p.window ? pos - p.window + 1 : 0;
  const uint count = pos - start + 1;
  const uint lo = b * p.block;
  const ulong stride = (ulong)p.blocks * (p.hd + 2);  // between query heads
  device float* part = partials + ((ulong)t * p.heads + kvh * g) * stride + (ulong)b * (p.hd + 2);
  // A block past this token's keys (an earlier token of the pass), which
  // attention_merge does not read.
  if (lo >= count) return;
  const uint here = min(p.block, count - lo);
  const uint hd4 = p.hd / 4, kv4 = p.kv_dim / 4;
  device const float4* q4 = (device const float4*)(q + ((ulong)t * p.heads + kvh * g) * p.hd);
  device const vec<T, 4>* k4 =
      (device const vec<T, 4>*)(keys + (ulong)(start + lo) * p.kv_dim + kvh * p.hd);

  // Scores: one SIMD group per key, lanes across head_dim, SPLIT_KEYS keys
  // per step so that their loads go out together.
  uint i = simd;
  for (; i + (SPLIT_KEYS - 1) * simds < here; i += SPLIT_KEYS * simds) {
    float d[SPLIT_KEYS][SPLIT_GROUP];
    for (uint k = 0; k < SPLIT_KEYS; k++) {
      for (uint j = 0; j < SPLIT_GROUP; j++) d[k][j] = 0.0f;
    }
    for (uint c = lane; c < hd4; c += 32) {
      float4 kc[SPLIT_KEYS];
      for (uint k = 0; k < SPLIT_KEYS; k++) kc[k] = float4(k4[(ulong)(i + k * simds) * kv4 + c]);
      for (uint j = 0; j < g; j++) {
        const float4 qc = q4[j * hd4 + c];
        for (uint k = 0; k < SPLIT_KEYS; k++) d[k][j] += dot(qc, kc[k]);
      }
    }
    for (uint k = 0; k < SPLIT_KEYS; k++) {
      for (uint j = 0; j < g; j++) {
        const float s = simd_sum(d[k][j]);
        if (lane == 0) scores[j * p.block + i + k * simds] = s * p.scale;
      }
    }
  }
  for (; i < here; i += simds) {
    float d[SPLIT_GROUP];
    for (uint j = 0; j < SPLIT_GROUP; j++) d[j] = 0.0f;
    for (uint c = lane; c < hd4; c += 32) {
      const float4 kc = float4(k4[(ulong)i * kv4 + c]);
      for (uint j = 0; j < g; j++) d[j] += dot(q4[j * hd4 + c], kc);
    }
    for (uint j = 0; j < g; j++) {
      const float s = simd_sum(d[j]);
      if (lane == 0) scores[j * p.block + i] = s * p.scale;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each SIMD group takes whole query heads: max, exponentials, their sum.
  for (uint j = simd; j < g; j += simds) {
    threadgroup float* row = scores + j * p.block;
    float m = -INFINITY;
    for (uint k = lane; k < here; k += 32) m = max(m, row[k]);
    m = simd_max(m);
    float sum = 0.0f;
    for (uint k = lane; k < here; k += 32) {
      const float e = exp(row[k] - m);
      row[k] = e;
      sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
      stats[j] = m;
      stats[SPLIT_GROUP + j] = sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Values: one thread per dimension, every query head of the group at once.
  device const T* v = values + (ulong)(start + lo) * p.kv_dim + kvh * p.hd;
  for (uint d = tid; d < p.hd; d += threads) {
    float acc[SPLIT_GROUP];
    for (uint j = 0; j < SPLIT_GROUP; j++) acc[j] = 0.0f;
    uint k = 0;
    for (; k + SPLIT_KEYS <= here; k += SPLIT_KEYS) {
      float value[SPLIT_KEYS];
      for (uint u = 0; u < SPLIT_KEYS; u++) value[u] = float(v[(ulong)(k + u) * p.kv_dim + d]);
      for (uint j = 0; j < g; j++) {
        for (uint u = 0; u < SPLIT_KEYS; u++) acc[j] += scores[j * p.block + k + u] * value[u];
      }
    }
    for (; k < here; k++) {
      const float value = float(v[(ulong)k * p.kv_dim + d]);
      for (uint j = 0; j < g; j++) acc[j] += scores[j * p.block + k] * value;
    }
    for (uint j = 0; j < g; j++) part[j * stride + d] = acc[j];
  }
  if (tid < g) {
    part[tid * stride + p.hd] = stats[tid];
    part[tid * stride + p.hd + 1] = stats[SPLIT_GROUP + tid];
  }
}

#define ATTENTION_SPLIT_KERNEL(name, T)                                                  \
  kernel void name(device const float* q [[buffer(0)]], device const T* keys [[buffer(1)]], \
                   device const T* values [[buffer(2)]], device float* partials [[buffer(3)]], \
                   constant AttentionSplitParams& p [[buffer(4)]],                       \
                   threadgroup float* scores [[threadgroup(0)]],                         \
                   uint3 tg [[threadgroup_position_in_grid]],                            \
                   uint tid [[thread_index_in_threadgroup]],                             \
                   uint3 size [[threads_per_threadgroup]],                               \
                   uint simd [[simdgroup_index_in_threadgroup]],                         \
                   uint lane [[thread_index_in_simdgroup]]) {                            \
    threadgroup float stats[2 * SPLIT_GROUP];                                            \
    attention_split_body<T>(q, keys, values, partials, p, scores, stats, tg, tid, size, simd, \
                            lane);                                                       \
  }
ATTENTION_SPLIT_KERNEL(attention_split, float)
ATTENTION_SPLIT_KERNEL(attention_split_f16, half)

// One threadgroup per (query head, token): the blocks of attention_split
// rescaled to their common largest score and summed.
kernel void attention_merge(device const float* partials [[buffer(0)]],
                            device const float* gate [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant AttentionSplitParams& p [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 size [[threads_per_threadgroup]]) {
  const uint h = tg.x, t = tg.y;
  const uint pos = p.position + t;
  const uint start = p.window > 0 && pos >= p.window ? pos - p.window + 1 : 0;
  const uint used = (pos - start + p.block) / p.block;  // blocks with keys
  device const float* part = partials + ((ulong)t * p.heads + h) * p.blocks * (p.hd + 2);
  float m = -INFINITY;
  for (uint b = 0; b < used; b++) m = max(m, part[b * (p.hd + 2) + p.hd]);
  float sum = 0.0f;
  for (uint b = 0; b < used; b++) {
    sum += part[b * (p.hd + 2) + p.hd + 1] * exp(part[b * (p.hd + 2) + p.hd] - m);
  }
  const float g = p.gated ? 1.0f / (1.0f + exp(-gate[t * p.heads + h])) : 1.0f;
  for (uint d = tid; d < p.hd; d += size.x) {
    float acc = 0.0f;
    for (uint b = 0; b < used; b++) {
      acc += part[b * (p.hd + 2) + d] * exp(part[b * (p.hd + 2) + p.hd] - m);
    }
    out[((ulong)t * p.heads + h) * p.hd + d] = p.gated ? (acc / sum) * g : acc / sum;
  }
}

// dst[i] = half(src[i]), clamped to the finite halves (an infinity would
// become NaN in attention) and rounded to nearest even: rows of a half KV
// cache.
kernel void f32_to_f16(device const float* src [[buffer(0)]],
                       device half* dst [[buffer(1)]],
                       constant uint& count [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  if (i < count) dst[i] = half(clamp(src[i], -65504.0f, 65504.0f));
}

// g = silu(g) * u.
kernel void swiglu(device float* g [[buffer(0)]],
                   device const float* u [[buffer(1)]],
                   constant uint& count [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  const float a = g[i];
  g[i] = (a / (1.0f + exp(-a))) * u[i];
}

// g = gelu_tanh(g) * u (PyTorch gelu(approximate='tanh'), used by Gemma 3).
kernel void geglu(device float* g [[buffer(0)]],
                  device const float* u [[buffer(1)]],
                  constant uint& count [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  const float a = g[i];
  const float arg = clamp(0.7978845608f * (a + 0.044715f * a * a * a), -20.0f, 20.0f);
  g[i] = 0.5f * a * (1.0f + tanh(arg)) * u[i];
}

struct SteerParams {
  uint cols;
  uint mode;
  float scale;
};

// A control vector on rows of `cols` values, one threadgroup per row.
// Mode 0 adds v to the row; mode 1 takes the unit direction v and removes
// scale times the row's component along it: x - (scale * (x . v)) v.
kernel void steer(device float* x [[buffer(0)]],
                  device const float* v [[buffer(1)]],
                  constant SteerParams& p [[buffer(2)]],
                  uint row [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint threads [[threads_per_threadgroup]],
                  uint simd [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scratch[32];
  device float* xr = x + (ulong)row * p.cols;
  if (p.mode == 0) {
    for (uint j = tid; j < p.cols; j += threads) xr[j] = xr[j] + v[j];
    return;
  }
  // Each thread reads and writes only its own columns, so the update needs
  // no barrier beyond the reduction's.
  float along = 0.0f;
  for (uint j = tid; j < p.cols; j += threads) along += xr[j] * v[j];
  along = group_sum(along, scratch, simd, lane, (threads + 31) / 32);
  const float c = p.scale * along;
  for (uint j = tid; j < p.cols; j += threads) xr[j] = xr[j] - c * v[j];
}

// dst += src, element by element: the residual add of a layer without
// sandwich norms.
kernel void add_f32(device const float* src [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    constant uint& count [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
  if (i < count) dst[i] = dst[i] + src[i];
}

kernel void copy_f32(device const float* src [[buffer(0)]],
                     device float* dst [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
  if (i < count) dst[i] = src[i];
}
)MSL";

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
// The decode GEMVs with 2 and 4 rows per SIMD group.
static __unsafe_unretained id<MTLComputePipelineState> gGemvQ8Rows[2], gGemvQ4Rows[2];
static id<MTLComputePipelineState> gDecodePipelines[4];  // keeps them alive
static id<MTLComputePipelineState> gGemvQ8, gGemmQ8, gGemvQ4, gGemmQ4, gGemmF32, gTouch, gRmsNorm, gHeadNormRope, gConv,
    gVisionConv, gAudioConv2d, gAudioBiasSilu, gAttention, gAttentionSplit, gAttentionMerge, gSwiglu, gGeglu, gCopy, gSteer, gAdd, gAttentionF16,
    gAttentionSplitF16, gF32ToF16, gAttentionLong, gAttentionLongF16, gAttentionTilesF32_64,
    gAttentionTilesF32_128, gAttentionTilesF16_128;
static double gLastGpuMs;
static const NSUInteger kRowsPerGroup = 8;
static const NSUInteger kGemmTokens = 8, kGemmRows = 4;
static const NSUInteger kDecodeGroupRows = 16;  // DECODE_GROUP_ROWS in the shader
// Rows per SIMD group of a one-token product (lab_gpu_set_decode_rows).
static const int64_t kDefaultDecodeRows = 2;
static int64_t gDecodeRows = kDefaultDecodeRows;

// The shapes of gemm_tiles, by the chunks they serve: rows and tokens per
// threadgroup and its threads. The small one keeps a few tokens spread over
// all of the GPU's cores; the larger ones decode each weight for more
// tokens. Two tokens stay with gemm_q8 and gemm_q4, which take less time.
enum { kGemmTileShapes = 3 };
typedef struct {
  NSUInteger rows, tokens, threads;
  int64_t minTokens;
} GemmTiles;
static const GemmTiles kGemmTiles[kGemmTileShapes] = {
    {32, 8, 128, 3}, {32, 32, 128, 17}, {64, 64, 256, 65}};
// Nil where the GPU has no SIMD-group matrices (before the A14 and M1).
static id<MTLComputePipelineState> gGemmQ8Tiles[kGemmTileShapes], gGemmQ4Tiles[kGemmTileShapes],
    gGemmF32Tiles[kGemmTileShapes];
static int gGemmTilesOn = 1;  // lab_gpu_set_gemm_tiles

// Buffers stay alive in gStrong until lab_gpu_release; gTable mirrors it
// without reference counting, so a lookup on the encoding path is a load.
// Released handles go to gFree and are handed out again.
enum { kMaxBuffers = 4096 };
static id<MTLBuffer> gStrong[kMaxBuffers];
static __unsafe_unretained id<MTLBuffer> gTable[kMaxBuffers];
static int64_t gFree[kMaxBuffers], gFreeCount, gBufferCount, gLive;
static int gReady;  // lab_gpu_init succeeded

// The command buffer being encoded, and its encoder.
static id<MTLCommandBuffer> gCmd;
static id<MTLComputeCommandEncoder> gEnc;
// The last command buffer committed without waiting, until lab_gpu_wait.
static id<MTLCommandBuffer> gPendingCmd;
static int64_t finish_pending(id<MTLCommandBuffer> cb);

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString* name) {
  NSError* error = nil;
  id<MTLComputePipelineState> state =
      [gDevice newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                             error:&error];
  if (state == nil) NSLog(@"lab_metal: %@: %@", name, error);
  return state;
}

// gemm_tiles in one shape, or nil where the GPU cannot run that many threads
// of it per threadgroup.
static id<MTLComputePipelineState> tiles_pipeline(id<MTLLibrary> library, const char* format,
                                                  const GemmTiles* shape) {
  id<MTLComputePipelineState> state =
      pipeline(library, [NSString stringWithFormat:@"gemm_%s_%dx%d", format, (int)shape->rows,
                                                   (int)shape->tokens]);
  return state.maxTotalThreadsPerThreadgroup >= shape->threads ? state : nil;
}

// Returns 1 on success, 0 if there is no Metal device or the shader fails
// to compile (the error is logged).
int64_t lab_gpu_init(void) {
  // Once per process: the buffers of every model share the device.
  if (gReady) return 1;
  @autoreleasepool {
    gDevice = MTLCreateSystemDefaultDevice();
    if (gDevice == nil) return 0;
    gQueue = [gDevice newCommandQueue];
    NSError* error = nil;
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    id<MTLLibrary> library = [gDevice newLibraryWithSource:kSource options:options error:&error];
    if (library == nil) {
      NSLog(@"lab_metal: %@", error);
      return 0;
    }
    gGemvQ8 = pipeline(library, @"gemv_q8");
    gGemmQ8 = pipeline(library, @"gemm_q8");
    gGemvQ4 = pipeline(library, @"gemv_q4");
    gGemmQ4 = pipeline(library, @"gemm_q4");
    gGemmF32 = pipeline(library, @"gemm_f32");
    gGemvQ8Rows[0] = gDecodePipelines[0] = pipeline(library, @"gemv_q8_r2");
    gGemvQ8Rows[1] = gDecodePipelines[1] = pipeline(library, @"gemv_q8_r4");
    gGemvQ4Rows[0] = gDecodePipelines[2] = pipeline(library, @"gemv_q4_r2");
    gGemvQ4Rows[1] = gDecodePipelines[3] = pipeline(library, @"gemv_q4_r4");
    if ([gDevice supportsFamily:MTLGPUFamilyApple7]) {
      for (int i = 0; i < kGemmTileShapes; i++) {
        gGemmQ8Tiles[i] = tiles_pipeline(library, "q8", &kGemmTiles[i]);
        gGemmQ4Tiles[i] = tiles_pipeline(library, "q4", &kGemmTiles[i]);
        gGemmF32Tiles[i] = tiles_pipeline(library, "f32", &kGemmTiles[i]);
      }
      gAttentionTilesF32_64 = pipeline(library, @"attention_tiles_f32_64");
      gAttentionTilesF32_128 = pipeline(library, @"attention_tiles_f32_128");
      gAttentionTilesF16_128 = pipeline(library, @"attention_tiles_f16_128");
    }
    gTouch = pipeline(library, @"touch");
    gRmsNorm = pipeline(library, @"rms_norm");
    gHeadNormRope = pipeline(library, @"head_norm_rope");
    gConv = pipeline(library, @"conv");
    gVisionConv = pipeline(library, @"vision_conv");
    gAudioConv2d = pipeline(library, @"audio_conv2d");
    gAudioBiasSilu = pipeline(library, @"audio_bias_silu");
    gAttention = pipeline(library, @"attention");
    // Optional: without them lab_gpu_enc_attention_split falls back to the
    // whole kernel.
    gAttentionSplit = pipeline(library, @"attention_split");
    gAttentionMerge = pipeline(library, @"attention_merge");
    gAttentionSplitF16 = pipeline(library, @"attention_split_f16");
    // A half KV cache (lab_gpu_supports_f16) needs these two.
    gAttentionF16 = pipeline(library, @"attention_f16");
    // Tokens past what the whole kernel's threadgroup memory holds
    // (lab_gpu_long_attention).
    gAttentionLong = pipeline(library, @"attention_long");
    gAttentionLongF16 = pipeline(library, @"attention_long_f16");
    gF32ToF16 = pipeline(library, @"f32_to_f16");
    gSwiglu = pipeline(library, @"swiglu");
    gGeglu = pipeline(library, @"geglu");
    gCopy = pipeline(library, @"copy_f32");
    gSteer = pipeline(library, @"steer");
    gAdd = pipeline(library, @"add_f32");
    gReady = gGemvQ8Rows[0] && gGemvQ8Rows[1] && gGemvQ4Rows[0] && gGemvQ4Rows[1] && gGemvQ8 &&
             gGemmQ8 && gGemvQ4 && gGemmQ4 && gGemmF32 && gTouch && gRmsNorm && gHeadNormRope && gConv &&
             gVisionConv && gAudioConv2d && gAudioBiasSilu && gAttention && gSwiglu && gGeglu && gCopy && gSteer && gAdd;
    return gReady;
  }
}

// Whether a half KV cache can be used (lab_gpu_enc_attention_f16,
// lab_gpu_enc_f32_to_f16).
int64_t lab_gpu_supports_f16(void) { return gAttentionF16 && gF32ToF16 ? 1 : 0; }

// Whether attention takes any number of keys: past what the whole kernel
// holds in threadgroup memory, lab_gpu_enc_attention switches to a tiled
// kernel. Otherwise gpu.dart caps maxSeq by lab_gpu_max_shared_memory.
int64_t lab_gpu_long_attention(void) {
  return gAttentionLong && (gAttentionLongF16 || !gAttentionF16) ? 1 : 0;
}

// Copies the device name into out (UTF-8, NUL-terminated).
void lab_gpu_device_name(char* out, int64_t capacity) {
  const char* name = gDevice.name.UTF8String;
  strlcpy(out, name ? name : "?", (size_t)capacity);
}

int64_t lab_gpu_max_buffer_length(void) { return (int64_t)gDevice.maxBufferLength; }

int64_t lab_gpu_max_shared_memory(void) {
  return (int64_t)gDevice.maxThreadgroupMemoryLength;
}

// Bytes the GPU can keep resident without hurting performance.
int64_t lab_gpu_recommended_working_set(void) {
  return (int64_t)gDevice.recommendedMaxWorkingSetSize;
}

// NSProcessInfo's thermal state: 0 nominal, 1 fair, 2 serious, 3 critical.
// Phones throttle from "fair" on, so measurements record it.
int64_t lab_gpu_thermal_state(void) {
  return (int64_t)[NSProcessInfo processInfo].thermalState;
}

int64_t lab_gpu_physical_memory(void) {
  return (int64_t)[NSProcessInfo processInfo].physicalMemory;
}

static int64_t add_buffer(id<MTLBuffer> b) {
  if (b == nil) return -1;
  int64_t handle;
  if (gFreeCount > 0) {
    handle = gFree[--gFreeCount];
  } else if (gBufferCount < kMaxBuffers) {
    handle = gBufferCount++;
  } else {
    return -1;
  }
  gStrong[handle] = b;
  gTable[handle] = b;
  gLive++;
  return handle;
}

// Releases a buffer and frees its handle for reuse. The GPU must be done
// with it: Dart waits for every command buffer it commits. A wrapped
// buffer leaves the memory it wraps alone.
void lab_gpu_release(int64_t handle) {
  if (handle < 0 || handle >= gBufferCount || gStrong[handle] == nil) return;
  gStrong[handle] = nil;
  gTable[handle] = nil;
  gFree[gFreeCount++] = handle;
  gLive--;
}

// Buffers not yet released, for leak checks.
int64_t lab_gpu_live_buffers(void) { return gLive; }

// A shared-storage buffer of `bytes` zeroed bytes; returns its handle, or -1.
int64_t lab_gpu_buffer(int64_t bytes) {
  @autoreleasepool {
    return add_buffer([gDevice newBufferWithLength:(NSUInteger)bytes
                                           options:MTLResourceStorageModeShared]);
  }
}

// A buffer the host reads after every command buffer, such as the logits.
// Apple GPUs share the host's memory, so it is an ordinary buffer.
int64_t lab_gpu_readback_buffer(int64_t bytes) { return lab_gpu_buffer(bytes); }

// Wraps existing memory, such as a mapped file, as a buffer without a copy.
// The address must be page-aligned; the length is rounded up to whole
// pages, which a mapping always covers. Returns the handle, or -1.
int64_t lab_gpu_wrap(void* address, int64_t bytes) {
  @autoreleasepool {
    const NSUInteger page = (NSUInteger)getpagesize();
    if ((uintptr_t)address % page != 0) return -1;
    const NSUInteger length = ((NSUInteger)bytes + page - 1) / page * page;
    return add_buffer([gDevice newBufferWithBytesNoCopy:address
                                                 length:length
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil]);
  }
}

// Whether lab_gpu_wrap copies: here it does not, so the GPU reads the
// wrapped memory itself and it must stay.
int64_t lab_gpu_wrap_copies(void) { return 0; }

// The CPU address of a buffer's memory.
void* lab_gpu_contents(int64_t handle) { return gTable[handle].contents; }

// Rows per SIMD group of the decode GEMVs: 2 or 4, or 1 (or 0) for gemv_q8
// and gemv_q4, the reference the others equal bit for bit. Negative
// restores the default; anything else is ignored.
void lab_gpu_set_decode_rows(int64_t rows) {
  if (rows < 0) gDecodeRows = kDefaultDecodeRows;
  if (rows == 0 || rows == 1) gDecodeRows = 1;
  if (rows == 2 || rows == 4) gDecodeRows = rows;
}
// Whether chunks of tokens go through gemm_tiles (the default), or through
// gemm_q8 and gemm_q4, the reference that equals the one-token kernels, and
// the lab, bit for bit. A negative value changes nothing. Returns whether the
// tiles are in use now: never on a GPU without SIMD-group matrices.
int64_t lab_gpu_set_gemm_tiles(int64_t on) {
  if (on >= 0) gGemmTilesOn = on != 0;
  return gGemmTilesOn && gGemmQ8Tiles[0] && gGemmQ4Tiles[0] ? 1 : 0;
}
int64_t lab_gpu_set_q8_group(int64_t invocations) { (void)invocations; return 0; }
int64_t lab_gpu_set_q8_vector(int64_t on) { (void)on; return 0; }
int64_t lab_gpu_register_q8_head(int64_t w, int64_t qs, int64_t rows, int64_t cols, int64_t q4Body) {
  (void)w; (void)qs; (void)rows; (void)cols; (void)q4Body; return 0;
}

// Per-kernel timing. Metal has no timestamps inside a command buffer, so
// while profiling is on every dispatch gets a command buffer of its own,
// committed and waited for (see `profiled`). The kernels then run with idle
// gaps between them, so the times show where a token's GPU time goes rather
// than what an unprofiled token costs. Kinds are in lab_vulkan.c's order.
enum {
  kKindGemvQ8 = 0,
  kKindGemmQ8 = 1,
  kKindGemvQ4 = 2,
  kKindGemmQ4 = 3,
  kKindRmsNorm = 4,
  kKindHeadNormRope = 5,
  kKindConv = 6,
  kKindAttention = 7,
  kKindSwiglu = 8,
  kKindCopy = 9,
  kKindSteer = 16,
  kKindAdd = 17,
  kKinds = 18
};
static int gProfiling;
static double gKindMs[kKinds];
static int64_t gKindCount[kKinds];
// GPU time and failures of the command buffers `profiled` split off since
// lab_gpu_begin.
static double gSplitMs;
static int gSplitFailed;

void lab_gpu_set_profiling(int64_t on) { gProfiling = on != 0; }

// Copies into ms and counts, per kernel kind, the GPU time and dispatches
// since the last call, and starts over. Returns the number of kinds.
int64_t lab_gpu_profile(double* ms, int64_t* counts, int64_t kinds) {
  for (int64_t k = 0; k < kinds && k < kKinds; k++) {
    ms[k] = gKindMs[k];
    counts[k] = gKindCount[k];
    gKindMs[k] = 0;
    gKindCount[k] = 0;
  }
  return kKinds;
}

// GPU execution time of the last waited command buffer, in milliseconds.
double lab_gpu_last_ms(void) { return gLastGpuMs; }

static void encode_gemv(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> gemv,
                        id<MTLBuffer> w, int64_t qsOffset, int64_t scalesOffset, id<MTLBuffer> x,
                        int64_t xOffset, id<MTLBuffer> y, int64_t yOffset, int64_t rows,
                        int64_t cols) {
  const uint32_t r = (uint32_t)rows, c = (uint32_t)cols;
  [enc setComputePipelineState:gemv];
  [enc setBuffer:w offset:(NSUInteger)qsOffset atIndex:0];
  [enc setBuffer:w offset:(NSUInteger)scalesOffset atIndex:1];
  [enc setBuffer:x offset:(NSUInteger)xOffset atIndex:2];
  [enc setBuffer:y offset:(NSUInteger)yOffset atIndex:3];
  [enc setBytes:&r length:sizeof r atIndex:4];
  [enc setBytes:&c length:sizeof c atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + kRowsPerGroup - 1) / kRowsPerGroup, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(32 * kRowsPerGroup, 1, 1)];
}

static void finish(id<MTLCommandBuffer> cb) {
  [cb commit];
  [cb waitUntilCompleted];
  gLastGpuMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// --- Measurements -----------------------------------------------------------

// One product, one command buffer, waited for: the granularity of calling
// the GPU once per matrix product. qs and scales are separate buffers.
void lab_metal_gemv_q8(int64_t qs, int64_t scales, int64_t x, int64_t y, int64_t rows,
                       int64_t cols) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const uint32_t r = (uint32_t)rows, c = (uint32_t)cols;
    [enc setComputePipelineState:gGemvQ8];
    [enc setBuffer:gTable[qs] offset:0 atIndex:0];
    [enc setBuffer:gTable[scales] offset:0 atIndex:1];
    [enc setBuffer:gTable[x] offset:0 atIndex:2];
    [enc setBuffer:gTable[y] offset:0 atIndex:3];
    [enc setBytes:&r length:sizeof r atIndex:4];
    [enc setBytes:&c length:sizeof c atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + kRowsPerGroup - 1) / kRowsPerGroup, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * kRowsPerGroup, 1, 1)];
    [enc endEncoding];
    finish(cb);
  }
}

// `count` products in one command buffer and one serial encoder: each
// dispatch finishes before the next starts, as a real layer chain needs,
// but the CPU waits once. The granularity of calling the GPU once per token.
void lab_metal_gemv_q8_batch(const int64_t* qs, const int64_t* scales, const int64_t* rows,
                             const int64_t* cols, int64_t count, int64_t x, int64_t y) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int64_t i = 0; i < count; i++) {
      const uint32_t r = (uint32_t)rows[i], c = (uint32_t)cols[i];
      [enc setComputePipelineState:gGemvQ8];
      [enc setBuffer:gTable[qs[i]] offset:0 atIndex:0];
      [enc setBuffer:gTable[scales[i]] offset:0 atIndex:1];
      [enc setBuffer:gTable[x] offset:0 atIndex:2];
      [enc setBuffer:gTable[y] offset:0 atIndex:3];
      [enc setBytes:&r length:sizeof r atIndex:4];
      [enc setBytes:&c length:sizeof c atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)r + kRowsPerGroup - 1) / kRowsPerGroup, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * kRowsPerGroup, 1, 1)];
    }
    [enc endEncoding];
    finish(cb);
  }
}

// The smallest dispatch, committed and waited for.
void lab_metal_touch(int64_t y) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [gQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:gTouch];
    [enc setBuffer:gTable[y] offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    finish(cb);
  }
}

// --- The forward pass: begin, encode kernels, commit ------------------------
//
// Every buffer argument is a handle plus a byte offset into it.

// Opens a command buffer and its serial compute encoder. Buffers are not
// retained per command buffer: gStrong keeps them alive.
void lab_gpu_begin(void) {
  @autoreleasepool {
    if (gPendingCmd != nil) {
      id<MTLCommandBuffer> pending = gPendingCmd;
      gPendingCmd = nil;
      finish_pending(pending);
    }
    gCmd = [gQueue commandBufferWithUnretainedReferences];
    gEnc = [gCmd computeCommandEncoder];
    gSplitMs = 0;
    gSplitFailed = 0;
  }
}

// With profiling on, runs the dispatch just encoded (of kernel kind `kind`)
// in a command buffer of its own, books its GPU time and opens the next.
static void profiled(int kind) {
  if (!gProfiling) return;
  @autoreleasepool {
    [gEnc endEncoding];
    [gCmd commit];
    [gCmd waitUntilCompleted];
    const double ms = (gCmd.GPUEndTime - gCmd.GPUStartTime) * 1000.0;
    gKindMs[kind] += ms;
    gKindCount[kind]++;
    gSplitMs += ms;
    if (gCmd.status == MTLCommandBufferStatusError) {
      NSLog(@"lab_metal: %@", gCmd.error);
      gSplitFailed = 1;
    }
    gCmd = [gQueue commandBufferWithUnretainedReferences];
    gEnc = [gCmd computeCommandEncoder];
  }
}

// Ends encoding and commits. With `wait`, blocks until the GPU is done and
// returns 0 if the command buffer failed (the error is logged), else 1.
int64_t lab_gpu_commit(int64_t wait) {
  @autoreleasepool {
    [gEnc endEncoding];
    gEnc = nil;
    id<MTLCommandBuffer> cb = gCmd;
    gCmd = nil;
    [cb commit];
    if (!wait) {
      gPendingCmd = cb;
      return 1;
    }
    return finish_pending(cb);
  }
}

// Waits for `cb` and books its GPU time; 0 if it failed (logged), else 1.
static int64_t finish_pending(id<MTLCommandBuffer> cb) {
  [cb waitUntilCompleted];
  gLastGpuMs = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 + gSplitMs;
  if (cb.status == MTLCommandBufferStatusError) {
    NSLog(@"lab_metal: %@", cb.error);
    return 0;
  }
  return gSplitFailed ? 0 : 1;
}

// Waits for the command buffer lab_gpu_commit(0) left running. Returns 0
// if it failed (logged), else 1, also when nothing is pending.
int64_t lab_gpu_wait(void) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = gPendingCmd;
    gPendingCmd = nil;
    return cb == nil ? 1 : finish_pending(cb);
  }
}

typedef struct {
  uint32_t rows, cols, n;
} GemmParams;

// One token (`byRows` holds the GEMVs for 2 and 4 rows per SIMD group, which
// take the same arguments as `gemv`) or a chunk of them (`tiles` holds
// gemm_tiles in the shapes of kGemmTiles, with `gemm`'s arguments).
static void encode_matmul(id<MTLComputePipelineState> gemv, id<MTLComputePipelineState> gemm,
                          __unsafe_unretained id<MTLComputePipelineState> const* byRows,
                          __strong id<MTLComputePipelineState> const* tiles,
                          int gemvKind, int64_t w, int64_t qsOffset, int64_t scalesOffset, int64_t x,
                          int64_t xOffset, int64_t y, int64_t yOffset, int64_t rows, int64_t cols,
                          int64_t n) {
  if (n == 1 && gDecodeRows > 1 && rows % gDecodeRows == 0) {
    const uint32_t r = (uint32_t)rows, c = (uint32_t)cols;
    [gEnc setComputePipelineState:byRows[gDecodeRows == 2 ? 0 : 1]];
    [gEnc setBuffer:gTable[w] offset:(NSUInteger)qsOffset atIndex:0];
    [gEnc setBuffer:gTable[w] offset:(NSUInteger)scalesOffset atIndex:1];
    [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:2];
    [gEnc setBuffer:gTable[y] offset:(NSUInteger)yOffset atIndex:3];
    [gEnc setBytes:&r length:sizeof r atIndex:4];
    [gEnc setBytes:&c length:sizeof c atIndex:5];
    [gEnc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + kDecodeGroupRows - 1) /
                                               kDecodeGroupRows,
                                           1, 1)
         threadsPerThreadgroup:MTLSizeMake(32 * kDecodeGroupRows / (NSUInteger)gDecodeRows, 1, 1)];
    profiled(gemvKind);
    return;
  }
  if (n == 1) {
    encode_gemv(gEnc, gemv, gTable[w], qsOffset, scalesOffset, gTable[x], xOffset, gTable[y],
                yOffset, rows, cols);
    profiled(gemvKind);
    return;
  }
  const GemmParams p = {(uint32_t)rows, (uint32_t)cols, (uint32_t)n};
  NSUInteger rowsPerGroup = kRowsPerGroup * kGemmRows, tokensPerGroup = kGemmTokens,
             threads = 32 * kRowsPerGroup;
  if (gGemmTilesOn) {
    // The largest shape for this many tokens that the GPU has.
    for (int i = 0; i < kGemmTileShapes && n >= kGemmTiles[i].minTokens; i++) {
      if (tiles[i] == nil) continue;
      gemm = tiles[i];
      rowsPerGroup = kGemmTiles[i].rows;
      tokensPerGroup = kGemmTiles[i].tokens;
      threads = kGemmTiles[i].threads;
    }
  }
  [gEnc setComputePipelineState:gemm];
  [gEnc setBuffer:gTable[w] offset:(NSUInteger)qsOffset atIndex:0];
  [gEnc setBuffer:gTable[w] offset:(NSUInteger)scalesOffset atIndex:1];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:2];
  [gEnc setBuffer:gTable[y] offset:(NSUInteger)yOffset atIndex:3];
  [gEnc setBytes:&p length:sizeof p atIndex:4];
  [gEnc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + rowsPerGroup - 1) / rowsPerGroup,
                                         ((NSUInteger)n + tokensPerGroup - 1) / tokensPerGroup, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  profiled(gemvKind + 1);
}

// Y = X W^T for n tokens, X [n, cols] and Y [n, rows], with W in Q8 inside
// buffer w at the given byte offsets: gemv_q8 for one token, else
// gemm_tiles (or gemm_q8, see lab_gpu_set_gemm_tiles).
void lab_gpu_enc_matmul_q8(int64_t w, int64_t qsOffset, int64_t scalesOffset, int64_t x,
                             int64_t xOffset, int64_t y, int64_t yOffset, int64_t rows,
                             int64_t cols, int64_t n) {
  encode_matmul(gGemvQ8, gGemmQ8, gGemvQ8Rows, gGemmQ8Tiles, kKindGemvQ8, w, qsOffset,
                scalesOffset, x, xOffset, y, yOffset, rows, cols, n);
}

// The same for Q4 weights.
void lab_gpu_enc_matmul_q4(int64_t w, int64_t qsOffset, int64_t scalesOffset, int64_t x,
                             int64_t xOffset, int64_t y, int64_t yOffset, int64_t rows,
                             int64_t cols, int64_t n) {
  encode_matmul(gGemvQ4, gGemmQ4, gGemvQ4Rows, gGemmQ4Tiles, kKindGemvQ4, w, qsOffset,
                scalesOffset, x, xOffset, y, yOffset, rows, cols, n);
}

// Y = X W^T for n tokens with float32 weights (cols a multiple of 4): uses
// SIMD-group tiles on Apple7+ when matrix chunks are enabled and cols is a
// multiple of 32, else gemm_f32.
void lab_gpu_enc_matmul_f32(int64_t w, int64_t wOffset, int64_t x, int64_t xOffset, int64_t y,
                            int64_t yOffset, int64_t rows, int64_t cols, int64_t n) {
  const GemmParams p = {(uint32_t)rows, (uint32_t)cols, (uint32_t)n};
  id<MTLComputePipelineState> gemm = gGemmF32;
  NSUInteger rowsPerGroup = kRowsPerGroup * kGemmRows, tokensPerGroup = kGemmTokens,
             threads = 32 * kRowsPerGroup;
  if (gGemmTilesOn && cols % 32 == 0) {
    for (int i = 0; i < kGemmTileShapes && n >= kGemmTiles[i].minTokens; i++) {
      if (gGemmF32Tiles[i] == nil) continue;
      gemm = gGemmF32Tiles[i];
      rowsPerGroup = kGemmTiles[i].rows;
      tokensPerGroup = kGemmTiles[i].tokens;
      threads = kGemmTiles[i].threads;
    }
  }
  [gEnc setComputePipelineState:gemm];
  [gEnc setBuffer:gTable[w] offset:(NSUInteger)wOffset atIndex:0];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:1];
  [gEnc setBuffer:gTable[y] offset:(NSUInteger)yOffset atIndex:2];
  [gEnc setBytes:&p length:sizeof p atIndex:3];
  [gEnc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rows + rowsPerGroup - 1) / rowsPerGroup,
                                         ((NSUInteger)n + tokensPerGroup - 1) / tokensPerGroup, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  profiled(kKindGemmQ8);
}

typedef struct {
  uint32_t cols;
  float eps;
  uint32_t accumulate;
} NormParams;

void lab_gpu_enc_rms_norm(int64_t x, int64_t xOffset, int64_t w, int64_t wOffset, int64_t out,
                            int64_t outOffset, int64_t rows, int64_t cols, double eps,
                            int64_t accumulate) {
  const NormParams p = {(uint32_t)cols, (float)eps, (uint32_t)(accumulate != 0)};
  [gEnc setComputePipelineState:gRmsNorm];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:0];
  [gEnc setBuffer:gTable[w] offset:(NSUInteger)wOffset atIndex:1];
  [gEnc setBuffer:gTable[out] offset:(NSUInteger)outOffset atIndex:2];
  [gEnc setBytes:&p length:sizeof p atIndex:3];
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindRmsNorm);
}

typedef struct {
  uint32_t hd;
  float eps;
  uint32_t xStride, ropeStride;
} HeadParams;

// Strides are in floats, between consecutive tokens of x and of rope.
void lab_gpu_enc_head_norm_rope(int64_t x, int64_t xOffset, int64_t xStride, int64_t w,
                                  int64_t wOffset, int64_t rope, int64_t ropeOffset,
                                  int64_t ropeStride, int64_t heads, int64_t hd, int64_t n,
                                  double eps) {
  const HeadParams p = {(uint32_t)hd, (float)eps, (uint32_t)xStride, (uint32_t)ropeStride};
  [gEnc setComputePipelineState:gHeadNormRope];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:0];
  [gEnc setBuffer:gTable[w] offset:(NSUInteger)wOffset atIndex:1];
  [gEnc setBuffer:gTable[rope] offset:(NSUInteger)ropeOffset atIndex:2];
  [gEnc setBytes:&p length:sizeof p atIndex:3];
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)n, 1)
       threadsPerThreadgroup:MTLSizeMake((NSUInteger)hd / 2, 1, 1)];
  profiled(kKindHeadNormRope);
}

typedef struct {
  uint32_t width, k, n;
} ConvParams;

// k must be at most 16 (MAX_CONV_K in the shader).
void lab_gpu_enc_conv(int64_t bcx, int64_t weight, int64_t weightOffset, int64_t history,
                        int64_t y, int64_t width, int64_t k, int64_t n) {
  const ConvParams p = {(uint32_t)width, (uint32_t)k, (uint32_t)n};
  [gEnc setComputePipelineState:gConv];
  [gEnc setBuffer:gTable[bcx] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[weight] offset:(NSUInteger)weightOffset atIndex:1];
  [gEnc setBuffer:gTable[history] offset:0 atIndex:2];
  [gEnc setBuffer:gTable[y] offset:0 atIndex:3];
  [gEnc setBytes:&p length:sizeof p atIndex:4];
  [gEnc dispatchThreads:MTLSizeMake((NSUInteger)width, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindConv);
}

typedef struct {
  uint32_t height, width, channels, k;
} VisionConvParams;

void lab_gpu_enc_vision_conv(int64_t bc, int64_t weight, int64_t weightOffset, int64_t tokens,
                             int64_t out, int64_t height, int64_t width, int64_t channels,
                             int64_t k) {
  const VisionConvParams p = {(uint32_t)height, (uint32_t)width, (uint32_t)channels, (uint32_t)k};
  [gEnc setComputePipelineState:gVisionConv];
  [gEnc setBuffer:gTable[bc] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[weight] offset:(NSUInteger)weightOffset atIndex:1];
  [gEnc setBuffer:gTable[tokens] offset:0 atIndex:2];
  [gEnc setBuffer:gTable[out] offset:0 atIndex:3];
  [gEnc setBytes:&p length:sizeof p atIndex:4];
  [gEnc dispatchThreadgroups:MTLSizeMake(((NSUInteger)channels + 255) / 256,
                                         (NSUInteger)(height * width), 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindConv);
}

typedef struct {
  uint32_t freq, time, nf, nt, channels, first, applySilu;
} AudioConv2dParams;

void lab_gpu_enc_audio_conv2d(int64_t x, int64_t xOffset, int64_t w, int64_t wOffset,
                              int64_t bias, int64_t biasOffset, int64_t out, int64_t outOffset,
                              int64_t freq, int64_t time, int64_t nf, int64_t nt,
                              int64_t channels, int64_t first, int64_t applySilu) {
  const AudioConv2dParams p = {(uint32_t)freq,     (uint32_t)time,
                               (uint32_t)nf,       (uint32_t)nt,
                               (uint32_t)channels, (uint32_t)(first != 0),
                               (uint32_t)(applySilu != 0)};
  [gEnc setComputePipelineState:gAudioConv2d];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:0];
  [gEnc setBuffer:gTable[w] offset:(NSUInteger)wOffset atIndex:1];
  [gEnc setBuffer:gTable[bias] offset:(NSUInteger)biasOffset atIndex:2];
  [gEnc setBuffer:gTable[out] offset:(NSUInteger)outOffset atIndex:3];
  [gEnc setBytes:&p length:sizeof p atIndex:4];
  [gEnc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(nf * channels) + 255) / 256,
                                         (NSUInteger)nt, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindConv);
}

typedef struct {
  uint32_t freq, time, channels, transpose;
} AudioBiasSiluParams;

void lab_gpu_enc_audio_bias_silu(int64_t x, int64_t xOffset, int64_t bias, int64_t biasOffset,
                                 int64_t out, int64_t outOffset, int64_t freq, int64_t time,
                                 int64_t channels, int64_t transpose) {
  const AudioBiasSiluParams p = {(uint32_t)freq, (uint32_t)time, (uint32_t)channels,
                                 (uint32_t)(transpose != 0)};
  [gEnc setComputePipelineState:gAudioBiasSilu];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:0];
  [gEnc setBuffer:gTable[bias] offset:(NSUInteger)biasOffset atIndex:1];
  [gEnc setBuffer:gTable[out] offset:(NSUInteger)outOffset atIndex:2];
  [gEnc setBytes:&p length:sizeof p atIndex:3];
  [gEnc dispatchThreadgroups:MTLSizeMake(((NSUInteger)(freq * channels) + 255) / 256,
                                         (NSUInteger)time, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindConv);
}

typedef struct {
  uint32_t position, window, heads, hd, kvDim, group;
  float scale;
  uint32_t gated, full, n;
} AttentionParams;

typedef struct {
  uint32_t position, window, heads, hd, kvDim, group;
  float scale;
  uint32_t gated, block, blocks;
} AttentionSplitParams;

// Attention of n tokens at positions position, ... over their KV cache;
// `window` 0 reads every earlier position, otherwise the last `window`
// including the token's own. A negative `gate` leaves heads ungated.
// With `half`, keys and values hold halves (attention_f16).
static void encode_attention(int half, int64_t q, int64_t keys, int64_t values, int64_t gate,
                             int64_t out, int64_t position, int64_t n, int64_t heads,
                             int64_t kvHeads, int64_t hd, int64_t window) {
  const int64_t last = position + n - 1;
  const int64_t keysOfLast = window > 0 && last >= window ? window : last + 1;
  const AttentionParams p = {(uint32_t)position,
                             (uint32_t)window,
                             (uint32_t)heads,
                             (uint32_t)hd,
                             (uint32_t)(kvHeads * hd),
                             (uint32_t)(heads / kvHeads),
                             (float)(1.0 / sqrt((double)hd)),
                             gate >= 0 ? 1u : 0u,
                             0u,
                             (uint32_t)n};
  const id<MTLComputePipelineState> tiled =
      gGemmTilesOn && n >= 16 && hd == 128
          ? (half ? gAttentionTilesF16_128 : gAttentionTilesF32_128)
          : nil;
  if (tiled != nil) {
    [gEnc setComputePipelineState:tiled];
    [gEnc setBuffer:gTable[q] offset:0 atIndex:0];
    [gEnc setBuffer:gTable[keys] offset:0 atIndex:1];
    [gEnc setBuffer:gTable[values] offset:0 atIndex:2];
    [gEnc setBuffer:gTable[gate >= 0 ? gate : q] offset:0 atIndex:3];
    [gEnc setBuffer:gTable[out] offset:0 atIndex:4];
    [gEnc setBytes:&p length:sizeof p atIndex:5];
    [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, ((NSUInteger)n + 31) / 32, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    profiled(kKindAttention);
    return;
  }
  // The whole kernel keeps every score of the last token in threadgroup
  // memory, next to 128 bytes of its own; past that, the tiled one.
  const BOOL fits =
      (NSUInteger)keysOfLast * 4 + 128 <= gDevice.maxThreadgroupMemoryLength;
  const id<MTLComputePipelineState> state =
      fits ? (half ? gAttentionF16 : gAttention) : (half ? gAttentionLongF16 : gAttentionLong);
  [gEnc setComputePipelineState:state];
  [gEnc setBuffer:gTable[q] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[keys] offset:0 atIndex:1];
  [gEnc setBuffer:gTable[values] offset:0 atIndex:2];
  // Ungated, the kernel never reads index 3; any buffer fills the slot.
  [gEnc setBuffer:gTable[gate >= 0 ? gate : q] offset:0 atIndex:3];
  [gEnc setBuffer:gTable[out] offset:0 atIndex:4];
  [gEnc setBytes:&p length:sizeof p atIndex:5];
  if (fits) {
    [gEnc setThreadgroupMemoryLength:((NSUInteger)keysOfLast * 4 + 15) / 16 * 16 atIndex:0];
  }
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)n, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  profiled(kKindAttention);
}

void lab_gpu_enc_attention(int64_t q, int64_t keys, int64_t values, int64_t gate, int64_t out,
                           int64_t position, int64_t n, int64_t heads, int64_t kvHeads,
                           int64_t hd, int64_t window) {
  encode_attention(0, q, keys, values, gate, out, position, n, heads, kvHeads, hd, window);
}

// lab_gpu_enc_attention over a cache of halves (lab_gpu_enc_f32_to_f16).
void lab_gpu_enc_attention_f16(int64_t q, int64_t keys, int64_t values, int64_t gate,
                               int64_t out, int64_t position, int64_t n, int64_t heads,
                               int64_t kvHeads, int64_t hd, int64_t window) {
  encode_attention(1, q, keys, values, gate, out, position, n, heads, kvHeads, hd, window);
}

// Bidirectional full attention over all n tokens (with optional per-head
// gate when gate >= 0), for vision and audio Depthformer layers. Uses
// SIMD-group tiles on Apple7+ when matrix chunks are enabled and head_dim
// is 64 or 128 (n >= 32), else the whole kernel while n scores fit in
// threadgroup memory, then the tiled long kernel.
void lab_gpu_enc_attention_full(int64_t q, int64_t keys, int64_t values, int64_t gate,
                                int64_t out, int64_t n, int64_t heads, int64_t kvHeads,
                                int64_t hd) {
  const AttentionParams p = {(uint32_t)n,
                             0u,
                             (uint32_t)heads,
                             (uint32_t)hd,
                             (uint32_t)(kvHeads * hd),
                             (uint32_t)(heads / kvHeads),
                             (float)(1.0 / sqrt((double)hd)),
                             gate >= 0 ? 1u : 0u,
                             1u,
                             (uint32_t)n};
  const id<MTLComputePipelineState> tiled =
      gGemmTilesOn && n >= 32
          ? (hd == 64 ? gAttentionTilesF32_64 : (hd == 128 ? gAttentionTilesF32_128 : nil))
          : nil;
  if (tiled != nil) {
    [gEnc setComputePipelineState:tiled];
    [gEnc setBuffer:gTable[q] offset:0 atIndex:0];
    [gEnc setBuffer:gTable[keys] offset:0 atIndex:1];
    [gEnc setBuffer:gTable[values] offset:0 atIndex:2];
    [gEnc setBuffer:gTable[gate >= 0 ? gate : q] offset:0 atIndex:3];
    [gEnc setBuffer:gTable[out] offset:0 atIndex:4];
    [gEnc setBytes:&p length:sizeof p atIndex:5];
    [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, ((NSUInteger)n + 31) / 32, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    profiled(kKindAttention);
    return;
  }
  const BOOL fits = (NSUInteger)n * 4 + 128 <= gDevice.maxThreadgroupMemoryLength;
  const id<MTLComputePipelineState> state = fits ? gAttention : gAttentionLong;
  [gEnc setComputePipelineState:state];
  [gEnc setBuffer:gTable[q] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[keys] offset:0 atIndex:1];
  [gEnc setBuffer:gTable[values] offset:0 atIndex:2];
  [gEnc setBuffer:gTable[gate >= 0 ? gate : q] offset:0 atIndex:3];
  [gEnc setBuffer:gTable[out] offset:0 atIndex:4];
  [gEnc setBytes:&p length:sizeof p atIndex:5];
  if (fits) {
    [gEnc setThreadgroupMemoryLength:((NSUInteger)n * 4 + 15) / 16 * 16 atIndex:0];
  }
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)n, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  profiled(kKindAttention);
}

// Attention of n tokens by blocks of `block` keys (attention_split, then
// attention_merge), for few tokens deep into the cache. partials holds
// n * heads * blocks * (hd + 2) floats, where blocks covers the last token's
// keys. Query heads per KV head may be at most 8. Without the split's
// pipelines this is lab_gpu_enc_attention.
static void encode_attention_split(int half, int64_t q, int64_t keys, int64_t values,
                                   int64_t gate, int64_t out, int64_t partials,
                                   int64_t position, int64_t n, int64_t heads, int64_t kvHeads,
                                   int64_t hd, int64_t window, int64_t block) {
  if (!(half ? gAttentionSplitF16 : gAttentionSplit) || !gAttentionMerge) {
    encode_attention(half, q, keys, values, gate, out, position, n, heads, kvHeads, hd, window);
    return;
  }
  const int64_t last = position + n - 1;
  const int64_t keysOfLast = window > 0 && last >= window ? window : last + 1;
  const int64_t blocks = (keysOfLast + block - 1) / block;
  const int64_t group = heads / kvHeads;
  const AttentionSplitParams p = {(uint32_t)position,
                                  (uint32_t)window,
                                  (uint32_t)heads,
                                  (uint32_t)hd,
                                  (uint32_t)(kvHeads * hd),
                                  (uint32_t)group,
                                  (float)(1.0 / sqrt((double)hd)),
                                  gate >= 0 ? 1u : 0u,
                                  (uint32_t)block,
                                  (uint32_t)blocks};
  [gEnc setComputePipelineState:half ? gAttentionSplitF16 : gAttentionSplit];
  [gEnc setBuffer:gTable[q] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[keys] offset:0 atIndex:1];
  [gEnc setBuffer:gTable[values] offset:0 atIndex:2];
  [gEnc setBuffer:gTable[partials] offset:0 atIndex:3];
  [gEnc setBytes:&p length:sizeof p atIndex:4];
  [gEnc setThreadgroupMemoryLength:((NSUInteger)(group * block) * 4 + 15) / 16 * 16 atIndex:0];
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)kvHeads, (NSUInteger)blocks, (NSUInteger)n)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  profiled(kKindAttention);
  [gEnc setComputePipelineState:gAttentionMerge];
  [gEnc setBuffer:gTable[partials] offset:0 atIndex:0];
  // Ungated, the kernel never reads index 1; any buffer fills the slot.
  [gEnc setBuffer:gTable[gate >= 0 ? gate : q] offset:0 atIndex:1];
  [gEnc setBuffer:gTable[out] offset:0 atIndex:2];
  [gEnc setBytes:&p length:sizeof p atIndex:3];
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)n, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  profiled(kKindAttention);
}

void lab_gpu_enc_attention_split(int64_t q, int64_t keys, int64_t values, int64_t gate,
                                 int64_t out, int64_t partials, int64_t position, int64_t n,
                                 int64_t heads, int64_t kvHeads, int64_t hd, int64_t window,
                                 int64_t block) {
  encode_attention_split(0, q, keys, values, gate, out, partials, position, n, heads, kvHeads,
                         hd, window, block);
}

// lab_gpu_enc_attention_split over a cache of halves.
void lab_gpu_enc_attention_split_f16(int64_t q, int64_t keys, int64_t values, int64_t gate,
                                     int64_t out, int64_t partials, int64_t position, int64_t n,
                                     int64_t heads, int64_t kvHeads, int64_t hd, int64_t window,
                                     int64_t block) {
  encode_attention_split(1, q, keys, values, gate, out, partials, position, n, heads, kvHeads,
                         hd, window, block);
}

// count floats of src from byte srcOffset to halves of dst from byte
// dstOffset, rounded to nearest even: rows into a half KV cache.
void lab_gpu_enc_f32_to_f16(int64_t src, int64_t srcOffset, int64_t dst, int64_t dstOffset,
                            int64_t count) {
  const uint32_t n = (uint32_t)count;
  [gEnc setComputePipelineState:gF32ToF16];
  [gEnc setBuffer:gTable[src] offset:(NSUInteger)srcOffset atIndex:0];
  [gEnc setBuffer:gTable[dst] offset:(NSUInteger)dstOffset atIndex:1];
  [gEnc setBytes:&n length:sizeof n atIndex:2];
  [gEnc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindCopy);
}

void lab_gpu_enc_swiglu(int64_t g, int64_t u, int64_t count) {
  const uint32_t n = (uint32_t)count;
  [gEnc setComputePipelineState:gSwiglu];
  [gEnc setBuffer:gTable[g] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[u] offset:0 atIndex:1];
  [gEnc setBytes:&n length:sizeof n atIndex:2];
  [gEnc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindSwiglu);
}

void lab_gpu_enc_geglu(int64_t g, int64_t u, int64_t count) {
  const uint32_t n = (uint32_t)count;
  [gEnc setComputePipelineState:gGeglu];
  [gEnc setBuffer:gTable[g] offset:0 atIndex:0];
  [gEnc setBuffer:gTable[u] offset:0 atIndex:1];
  [gEnc setBytes:&n length:sizeof n atIndex:2];
  [gEnc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindSwiglu);
}

void lab_gpu_enc_copy(int64_t src, int64_t srcOffset, int64_t dst, int64_t dstOffset,
                        int64_t count) {
  const uint32_t n = (uint32_t)count;
  [gEnc setComputePipelineState:gCopy];
  [gEnc setBuffer:gTable[src] offset:(NSUInteger)srcOffset atIndex:0];
  [gEnc setBuffer:gTable[dst] offset:(NSUInteger)dstOffset atIndex:1];
  [gEnc setBytes:&n length:sizeof n atIndex:2];
  [gEnc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindCopy);
}

// dst[dstOffset ...] += src[srcOffset ...], `count` floats.
void lab_gpu_enc_add(int64_t src, int64_t srcOffset, int64_t dst, int64_t dstOffset,
                     int64_t count) {
  const uint32_t n = (uint32_t)count;
  [gEnc setComputePipelineState:gAdd];
  [gEnc setBuffer:gTable[src] offset:(NSUInteger)srcOffset atIndex:0];
  [gEnc setBuffer:gTable[dst] offset:(NSUInteger)dstOffset atIndex:1];
  [gEnc setBytes:&n length:sizeof n atIndex:2];
  [gEnc dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindAdd);
}

typedef struct {
  uint32_t cols, mode;
  float scale;
} SteerParams;

// Applies a control vector, v at vOffset, to `rows` rows of `cols` floats
// at x + xOffset: mode 0 adds it, mode 1 projects the unit direction v out
// of each row, scaled by `scale`.
void lab_gpu_enc_steer(int64_t x, int64_t xOffset, int64_t v, int64_t vOffset, int64_t rows,
                       int64_t cols, int64_t mode, double scale) {
  const SteerParams p = {(uint32_t)cols, (uint32_t)mode, (float)scale};
  [gEnc setComputePipelineState:gSteer];
  [gEnc setBuffer:gTable[x] offset:(NSUInteger)xOffset atIndex:0];
  [gEnc setBuffer:gTable[v] offset:(NSUInteger)vOffset atIndex:1];
  [gEnc setBytes:&p length:sizeof p atIndex:2];
  [gEnc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  profiled(kKindSteer);
}
