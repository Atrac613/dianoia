// Stage 5a: native CPU kernels for Dart, called through dart:ffi.
//
// lab_gemv_f32 uses the summation order of lfm3's Dart gemv (eight 4-lane
// accumulators; lane l of accumulator v sums elements with j / 4 % 8 == v
// and j % 4 == l, leftover vectors to accumulator 0, accumulators combined
// as ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)), lanes as
// (l0 + l1) + (l2 + l3)), and multiply and add stay separate
// (-ffp-contract=off), so its output equals the Dart kernel's bit for bit.
//
// Unlike Dart isolates, native threads share memory, so the rows of one
// product are split across threads with no copying and no messages.
//
// The kernels are written for arm64 NEON. On x86-64 (Windows) each has a
// twin in SSE and AVX2 that does the same float operations in the same
// order, four lanes wide and fused where NEON fuses, so a matrix product
// gives the arm64 result bit for bit. Only exp and expf, from each platform's C
// library, may differ.

#if defined(__aarch64__) || defined(_M_ARM64)
#define LAB_NEON 1
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <float.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif !defined(_WIN32)
#include <pthread.h>
#include <sys/auxv.h>
#endif

// A DLL exports only what it is told to.
#ifdef _WIN32
#define LAB_EXPORT __declspec(dllexport)
#else
#define LAB_EXPORT
#endif

// Whether this CPU runs the kernels: they are compiled for the int8 dot
// product (sdot), which arm64 CPUs before ARMv8.2 lack, or on x86-64 for
// AVX2, FMA and F16C (Haswell, Zen and later), so calling any other function
// of this library there may stop the app on an illegal instruction. This
// one only asks the OS or the CPU.
LAB_EXPORT int64_t lab_cpu_supported(void) {
#if defined(__APPLE__)
  int64_t on = 0;
  size_t size = sizeof on;
  return sysctlbyname("hw.optional.arm.FEAT_DotProd", &on, &size, NULL, 0) == 0 && on != 0;
#elif defined(HWCAP_ASIMDDP)
  return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(_M_X64)
  int info[4];
  __cpuid(info, 0);
  if (info[0] < 7) return 0;
  __cpuid(info, 1);
  // FMA, OSXSAVE, AVX and F16C, and the OS saves the 256-bit registers.
  const int ecx = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29);
  if ((info[2] & ecx) != ecx || (_xgetbv(0) & 6) != 6) return 0;
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 5)) != 0;  // AVX2
#else
  return 0;
#endif
}

// Memory the kernels read: 128-byte aligned (Apple Silicon cache line),
// zeroed. Dart views it with Pointer.asTypedList, so nothing is copied.
LAB_EXPORT void* lab_alloc(int64_t bytes) {
#ifdef _WIN32
  void* p = _aligned_malloc((size_t)bytes, 128);
  if (p == NULL) return NULL;
#else
  void* p = NULL;
  if (posix_memalign(&p, 128, (size_t)bytes) != 0) return NULL;
#endif
  memset(p, 0, (size_t)bytes);
  return p;
}

#ifdef _WIN32
LAB_EXPORT void lab_free(void* p) { _aligned_free(p); }
#else
LAB_EXPORT void lab_free(void* p) { free(p); }
#endif

// Maps a whole file read-only and stores its size in *size. The pages are
// loaded on first touch and stay clean, so the OS can drop and re-read them
// under memory pressure instead of swapping. Returns NULL on failure.
LAB_EXPORT void* lab_map_file(const char* path, int64_t* size) {
#ifdef _WIN32
  // The path is UTF-8; Windows takes UTF-16.
  const int chars = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
  if (chars == 0) return NULL;
  wchar_t* wide = (wchar_t*)malloc((size_t)chars * sizeof(wchar_t));
  if (wide == NULL) return NULL;
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, chars);
  const HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  free(wide);
  if (file == INVALID_HANDLE_VALUE) return NULL;
  LARGE_INTEGER length;
  HANDLE mapping = NULL;
  if (GetFileSizeEx(file, &length) && length.QuadPart > 0) {
    mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
  }
  CloseHandle(file);
  if (mapping == NULL) return NULL;
  // The view keeps the mapping, and the mapping the file, open.
  void* p = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(mapping);
  if (p == NULL) return NULL;
  *size = (int64_t)length.QuadPart;
  return p;
#else
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return NULL;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size == 0) {
    close(fd);
    return NULL;
  }
  void* p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return NULL;
  *size = (int64_t)st.st_size;
  return p;
#endif
}

#ifdef _WIN32
LAB_EXPORT void lab_unmap_file(void* p, int64_t size) {
  (void)size;
  UnmapViewOfFile(p);
}
#else
LAB_EXPORT void lab_unmap_file(void* p, int64_t size) { munmap(p, (size_t)size); }
#endif

// Gives a mapped file's resident pages back to the OS, for when a copy of
// it lives elsewhere, such as in GPU memory. The mapping stays valid: the
// mapping is read-only, so a later read faults the page back in from the
// file. `p` must be the start of a mapping from lab_map_file.
#ifdef _WIN32
LAB_EXPORT void lab_evict_file(void* p, int64_t size) {
  // Unlocking pages that are not locked takes them out of the working set.
  VirtualUnlock(p, (SIZE_T)size);
}
#else
LAB_EXPORT void lab_evict_file(void* p, int64_t size) {
  madvise(p, (size_t)size, MADV_DONTNEED);
}
#endif

// For measuring the cost of a Dart-to-C call by itself.
LAB_EXPORT int64_t lab_nop(int64_t x) { return x + 1; }

#ifdef LAB_NEON
static inline float lane_sum(float32x4_t v) {
  const float32x4_t t = vaddq_f32(v, vrev64q_f32(v));
  return vgetq_lane_f32(t, 0) + vgetq_lane_f32(t, 2);
}

static void gemv_rows(const float* w, const float* x, float* y, int64_t r0,
                      int64_t r1, int64_t cols) {
  const int64_t kv = cols / 4;
  const int64_t main_v = kv - kv % 8;
  for (int64_t i = r0; i < r1; i++) {
    const float* row = w + i * cols;
    float32x4_t a[8];
    for (int l = 0; l < 8; l++) a[l] = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j < main_v; j += 8) {
      for (int l = 0; l < 8; l++) {
        a[l] = vaddq_f32(a[l], vmulq_f32(vld1q_f32(row + 4 * (j + l)),
                                         vld1q_f32(x + 4 * (j + l))));
      }
    }
    for (; j < kv; j++) {
      a[0] = vaddq_f32(a[0], vmulq_f32(vld1q_f32(row + 4 * j), vld1q_f32(x + 4 * j)));
    }
    const float32x4_t v =
        vaddq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])),
                  vaddq_f32(vaddq_f32(a[4], a[5]), vaddq_f32(a[6], a[7])));
    y[i] = lane_sum(v);
  }
}
#else
// (v0 + v1) + (v2 + v3), as the NEON lane_sum.
static inline float lane_sum(__m128 v) {
  const __m128 t = _mm_add_ps(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehl_ps(t, t)));
}

static void gemv_rows(const float* w, const float* x, float* y, int64_t r0,
                      int64_t r1, int64_t cols) {
  const int64_t kv = cols / 4;
  const int64_t main_v = kv - kv % 8;
  for (int64_t i = r0; i < r1; i++) {
    const float* row = w + i * cols;
    __m128 a[8];
    for (int l = 0; l < 8; l++) a[l] = _mm_setzero_ps();
    int64_t j = 0;
    for (; j < main_v; j += 8) {
      for (int l = 0; l < 8; l++) {
        a[l] = _mm_add_ps(a[l], _mm_mul_ps(_mm_loadu_ps(row + 4 * (j + l)),
                                           _mm_loadu_ps(x + 4 * (j + l))));
      }
    }
    for (; j < kv; j++) {
      a[0] = _mm_add_ps(a[0], _mm_mul_ps(_mm_loadu_ps(row + 4 * j), _mm_loadu_ps(x + 4 * j)));
    }
    const __m128 v =
        _mm_add_ps(_mm_add_ps(_mm_add_ps(a[0], a[1]), _mm_add_ps(a[2], a[3])),
                   _mm_add_ps(_mm_add_ps(a[4], a[5]), _mm_add_ps(a[6], a[7])));
    y[i] = lane_sum(v);
  }
}
#endif

// Row chunks per OpenMP thread (see lab_gemm_q8).
enum { CHUNKS_PER_THREAD = 8 };

// Row boundaries for thread t of n, even so every thread gets whole pairs.
static int64_t boundary(int64_t rows, int64_t t, int64_t n) {
  return t == n ? rows : (rows * t / n) & ~(int64_t)1;
}

#ifdef _WIN32
// Windows has no OpenMP runtime to ship, so the kernels use the process's
// thread pool instead: `workers` threads, the caller among them, take
// chunks in turn from a shared counter, so faster cores take more (the
// dynamic schedule of the OpenMP path).
typedef void (*ChunkFn)(const void* job, int64_t chunk, int64_t chunks);

typedef struct {
  ChunkFn fn;
  const void* job;
  int64_t chunks;
  volatile LONG64 next;
} Chunks;

static void take_chunks(Chunks* p) {
  for (int64_t c; (c = InterlockedIncrement64(&p->next) - 1) < p->chunks;) {
    p->fn(p->job, c, p->chunks);
  }
}

static void CALLBACK chunk_worker(PTP_CALLBACK_INSTANCE instance, void* arg, PTP_WORK work) {
  (void)instance;
  (void)work;
  take_chunks((Chunks*)arg);
}

static void parallel_chunks(int64_t workers, int64_t chunks, ChunkFn fn, const void* job) {
  Chunks p = {fn, job, chunks, 0};
  const PTP_WORK work =
      workers > 1 && chunks > 1 ? CreateThreadpoolWork(chunk_worker, &p, NULL) : NULL;
  for (int64_t w = 1; work != NULL && w < workers && w < chunks; w++) SubmitThreadpoolWork(work);
  take_chunks(&p);
  if (work != NULL) {
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    CloseThreadpoolWork(work);
  }
}

typedef struct {
  const float *w, *x;
  float* y;
  int64_t rows, cols;
} Gemv;

static void gemv_chunk(const void* job, int64_t c, int64_t chunks) {
  const Gemv* g = (const Gemv*)job;
  gemv_rows(g->w, g->x, g->y, boundary(g->rows, c, chunks), boundary(g->rows, c + 1, chunks),
            g->cols);
}
#elif !defined(__APPLE__)
typedef struct {
  const float *w, *x;
  float* y;
  int64_t r0, r1, cols;
} Job;

static void* run_job(void* arg) {
  const Job* j = (const Job*)arg;
  gemv_rows(j->w, j->x, j->y, j->r0, j->r1, j->cols);
  return NULL;
}
#endif

// y[0:rows] = w[rows, cols] x, rows split across `threads` threads.
LAB_EXPORT void lab_gemv_f32(const float* w, const float* x, float* y, int64_t rows,
                             int64_t cols, int64_t threads) {
  if (threads <= 1) {
    gemv_rows(w, x, y, 0, rows, cols);
    return;
  }
#ifdef __APPLE__
  dispatch_apply((size_t)threads, DISPATCH_APPLY_AUTO, ^(size_t t) {
    gemv_rows(w, x, y, boundary(rows, (int64_t)t, threads),
              boundary(rows, (int64_t)t + 1, threads), cols);
  });
#elif defined(_WIN32)
  const Gemv g = {w, x, y, rows, cols};
  parallel_chunks(threads, threads, gemv_chunk, &g);
#else
  pthread_t ids[64];
  Job jobs[64];
  const int64_t n = threads > 64 ? 64 : threads;
  for (int64_t t = 0; t < n; t++) {
    jobs[t] = (Job){w, x, y, boundary(rows, t, n), boundary(rows, t + 1, n), cols};
    pthread_create(&ids[t], NULL, run_job, &jobs[t]);
  }
  for (int64_t t = 0; t < n; t++) pthread_join(ids[t], NULL);
#endif
}

// Apple's BLAS, as a reference point. Returns 0 where it is unavailable.
LAB_EXPORT int64_t lab_gemv_accelerate(const float* w, const float* x, float* y,
                                       int64_t rows, int64_t cols) {
#ifdef __APPLE__
  cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)rows, (int)cols, 1.0f, w,
              (int)cols, x, 1, 0.0f, y, 1);
  return 1;
#else
  (void)w; (void)x; (void)y; (void)rows; (void)cols;
  return 0;
#endif
}

typedef void (*VisionChunk)(const void*, int64_t, int64_t);
static void vision_parallel(int64_t threads, int64_t tasks, VisionChunk fn, const void* job);

typedef struct {
  const float *x, *w, *bias;
  float* y;
  int64_t channels, freq, time, first;
} AudioDepthwiseJob;

static void audio_depthwise_chunk(const void* data, int64_t chunk, int64_t chunks) {
  const AudioDepthwiseJob* j = (const AudioDepthwiseJob*)data;
  const int64_t c0 = j->channels * chunk / chunks;
  const int64_t c1 = j->channels * (chunk + 1) / chunks;
  const int64_t freq = j->freq, time = j->time;
  const int64_t nf = (freq + 1) / 2, nt = (time + 1) / 2;
  for (int64_t c = c0; c < c1; c++) {
    const float* input = j->x + (j->first ? 0 : c * freq * time);
    const float* flt = j->w + c * 9;
    const float b = j->bias[c];
    const double w00 = flt[0], w01 = flt[1], w02 = flt[2];
    const double w10 = flt[3], w11 = flt[4], w12 = flt[5];
    const double w20 = flt[6], w21 = flt[7], w22 = flt[8];
    for (int64_t f = 0; f < nf; f++) {
      const int64_t sy0 = 2 * f - 1, sy1 = 2 * f, sy2 = 2 * f + 1;
      const float* r0 = sy0 >= 0 && sy0 < freq ? input + sy0 * time : NULL;
      const float* r1 = sy1 >= 0 && sy1 < freq ? input + sy1 * time : NULL;
      const float* r2 = sy2 >= 0 && sy2 < freq ? input + sy2 * time : NULL;
      float* dst = j->y + (c * nf + f) * nt;
      // Left boundary (t = 0) and right boundary (t = nt - 1) check kx bounds.
      for (int64_t edge = 0; edge < 2; edge++) {
        const int64_t t = edge == 0 ? 0 : nt - 1;
        if (edge == 1 && nt <= 1) break;
        const int64_t st = 2 * t;
        double sum = 0.0;
        if (r0) {
          if (st - 1 >= 0 && st - 1 < time) sum += (double)r0[st - 1] * w00;
          if (st >= 0 && st < time) sum += (double)r0[st] * w01;
          if (st + 1 >= 0 && st + 1 < time) sum += (double)r0[st + 1] * w02;
        }
        if (r1) {
          if (st - 1 >= 0 && st - 1 < time) sum += (double)r1[st - 1] * w10;
          if (st >= 0 && st < time) sum += (double)r1[st] * w11;
          if (st + 1 >= 0 && st + 1 < time) sum += (double)r1[st + 1] * w12;
        }
        if (r2) {
          if (st - 1 >= 0 && st - 1 < time) sum += (double)r2[st - 1] * w20;
          if (st >= 0 && st < time) sum += (double)r2[st] * w21;
          if (st + 1 >= 0 && st + 1 < time) sum += (double)r2[st + 1] * w22;
        }
        dst[t] = (float)sum + b;
      }
      // Interior t in [1, nt - 2]: 2*t - 1 >= 1 and 2*t + 1 < time always hold.
      for (int64_t t = 1; t < nt - 1; t++) {
        const int64_t st = 2 * t;
        double sum = 0.0;
        if (r0) {
          sum += (double)r0[st - 1] * w00;
          sum += (double)r0[st] * w01;
          sum += (double)r0[st + 1] * w02;
        }
        if (r1) {
          sum += (double)r1[st - 1] * w10;
          sum += (double)r1[st] * w11;
          sum += (double)r1[st + 1] * w12;
        }
        if (r2) {
          sum += (double)r2[st - 1] * w20;
          sum += (double)r2[st] * w21;
          sum += (double)r2[st + 1] * w22;
        }
        dst[t] = (float)sum + b;
      }
    }
  }
}

// The audio stem's 3x3 stride-2 convolutions in [channel, frequency, time]
// order. The first layer shares the single mel channel across filters.
LAB_EXPORT void lab_audio_depthwise(const float* x, const float* w,
                                    const float* bias, float* y, int64_t channels,
                                    int64_t freq, int64_t time, int64_t first,
                                    int64_t threads) {
  const AudioDepthwiseJob job = {x, w, bias, y, channels, freq, time, first};
  vision_parallel(threads, channels, audio_depthwise_chunk, &job);
}

#ifdef __APPLE__
typedef struct {
  float* y;
  const float* bias;
  int64_t channels, positions;
} AudioBiasJob;

static void audio_bias_chunk(const void* data, int64_t chunk, int64_t chunks) {
  const AudioBiasJob* j = (const AudioBiasJob*)data;
  const int64_t r0 = j->channels * chunk / chunks;
  const int64_t r1 = j->channels * (chunk + 1) / chunks;
  const int64_t n = j->positions;
  for (int64_t row = r0; row < r1; row++) {
    const float b = j->bias[row];
    float* dst = j->y + row * n;
    for (int64_t i = 0; i < n; i++) dst[i] += b;
  }
}
#else
typedef struct {
  const float* x;
  const float* w;
  const float* bias;
  float* y;
  int64_t channels, positions;
} AudioPointwiseJob;

static void audio_pointwise_chunk(const void* data, int64_t chunk,
                                  int64_t chunks) {
  const AudioPointwiseJob* j = (const AudioPointwiseJob*)data;
  const int64_t c = j->channels, n = j->positions;
  const int64_t r0 = c * chunk / chunks;
  const int64_t r1 = c * (chunk + 1) / chunks;
  for (int64_t out_c = r0; out_c < r1; out_c++) {
    float* dst = j->y + out_c * n;
    const float b = j->bias[out_c];
    for (int64_t i = 0; i < n; i++) dst[i] = b;
    const float* wrow = j->w + out_c * c;
    for (int64_t in_c = 0; in_c < c; in_c++) {
      const float wt = wrow[in_c];
      const float* src = j->x + in_c * n;
      for (int64_t i = 0; i < n; i++) dst[i] += wt * src[i];
    }
  }
}
#endif

// A 1x1 convolution is W[channels, channels] * X[channels, positions].
// Accelerate consumes the channel-major feature map directly on Apple;
// Android and Windows parallelize across output channels in C.
LAB_EXPORT int64_t lab_audio_pointwise(const float* x, const float* w,
                                        const float* bias, float* y,
                                        int64_t channels, int64_t positions,
                                        int64_t threads) {
#ifdef __APPLE__
  const int c = (int)channels, n = (int)positions;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c, n, c, 1.0f,
              w, c, x, n, 0.0f, y, n);
  const AudioBiasJob job = {y, bias, channels, positions};
  vision_parallel(threads, channels, audio_bias_chunk, &job);
  return 1;
#else
  const AudioPointwiseJob job = {x, w, bias, y, channels, positions};
  vision_parallel(threads, channels, audio_pointwise_chunk, &job);
  return 1;
#endif
}

// ---------------------------------------------------------------- Q8
//
// llama.cpp's Q8_0 idea in a plain layout: per row, blocks of 32 weights
// share a float scale and store int8 q = round(w / scale), |q| <= 127.
// Native code can widen int8 with shifts and multiply int8 pairs with sdot,
// neither of which Dart's SIMD offers.

enum { Q8_BLOCK = 32 };

LAB_EXPORT void lab_quantize_q8(const float* w, int8_t* qs, float* scales, int64_t rows,
                                int64_t cols) {
  const int64_t blocks = cols / Q8_BLOCK;
  for (int64_t r = 0; r < rows; r++) {
    for (int64_t b = 0; b < blocks; b++) {
      const float* src = w + r * cols + b * Q8_BLOCK;
      float amax = 0.0f;
      for (int k = 0; k < Q8_BLOCK; k++) {
        const float a = src[k] < 0 ? -src[k] : src[k];
        if (a > amax) amax = a;
      }
      const float scale = amax / 127.0f;
      const float inv = scale > 0 ? 1.0f / scale : 0.0f;
      scales[r * blocks + b] = scale;
      for (int k = 0; k < Q8_BLOCK; k++) {
        float q = src[k] * inv;
        q = q < 0 ? q - 0.5f : q + 0.5f;  // round half away from zero
        int v = (int)q;
        qs[r * cols + b * Q8_BLOCK + k] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
      }
    }
  }
}

#ifdef LAB_NEON
// Weights int8, input float: widen each int8 to float and multiply.
static float dot_q8_f32(const int8_t* row, const float* row_scales,
                        const float* x, int64_t blocks) {
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < blocks; b++) {
    float32x4_t s = vdupq_n_f32(0.0f);
    for (int h = 0; h < 2; h++) {
      const int8x16_t q = vld1q_s8(row + b * Q8_BLOCK + 16 * h);
      const int16x8_t lo = vmovl_s8(vget_low_s8(q));
      const int16x8_t hi = vmovl_high_s8(q);
      const float* xb = x + b * Q8_BLOCK + 16 * h;
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(xb));
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(lo)), vld1q_f32(xb + 4));
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(xb + 8));
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(hi)), vld1q_f32(xb + 12));
    }
    acc = vfmaq_n_f32(acc, s, row_scales[b]);
  }
  return lane_sum(acc);
}

// Weights and input both int8 (the input quantized per block once per
// product, as llama.cpp does): sdot multiplies 16 int8 pairs into four
// int32 sums per instruction.
static float dot_q8_sdot(const int8_t* row, const float* row_scales,
                         const int8_t* xq, const float* xs, int64_t blocks) {
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < blocks; b++) {
    int32x4_t d = vdupq_n_s32(0);
    d = vdotq_s32(d, vld1q_s8(row + b * Q8_BLOCK), vld1q_s8(xq + b * Q8_BLOCK));
    d = vdotq_s32(d, vld1q_s8(row + b * Q8_BLOCK + 16), vld1q_s8(xq + b * Q8_BLOCK + 16));
    acc = vfmaq_n_f32(acc, vcvtq_f32_s32(d), row_scales[b] * xs[b]);
  }
  return lane_sum(acc);
}
#else
// s plus 16 int8 weights times 16 floats, four lanes at a time in NEON's
// order.
static inline __m128 fma16_i8(__m128 s, __m128i q, const float* xb) {
  s = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q)), _mm_loadu_ps(xb), s);
  s = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q, 4))),
                   _mm_loadu_ps(xb + 4), s);
  s = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q, 8))),
                   _mm_loadu_ps(xb + 8), s);
  return _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q, 12))),
                      _mm_loadu_ps(xb + 12), s);
}

// Two sdots over a block of 32 int8 pairs: lane l sums bytes 4l..4l+3 of
// both halves. x86 multiplies unsigned by signed bytes, so |x| meets w with
// x's sign; exact while no value is -128, which the quantizers never write.
static inline __m128i sdot_block(__m256i w, __m256i x) {
  const __m256i pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(w, x));
  const __m256i quads = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
  return _mm_add_epi32(_mm256_castsi256_si128(quads), _mm256_extracti128_si256(quads, 1));
}

static float dot_q8_f32(const int8_t* row, const float* row_scales,
                        const float* x, int64_t blocks) {
  __m128 acc = _mm_setzero_ps();
  for (int64_t b = 0; b < blocks; b++) {
    __m128 s = _mm_setzero_ps();
    for (int h = 0; h < 2; h++) {
      s = fma16_i8(s, _mm_loadu_si128((const __m128i*)(row + b * Q8_BLOCK + 16 * h)),
                   x + b * Q8_BLOCK + 16 * h);
    }
    acc = _mm_fmadd_ps(s, _mm_set1_ps(row_scales[b]), acc);
  }
  return lane_sum(acc);
}

static float dot_q8_sdot(const int8_t* row, const float* row_scales,
                         const int8_t* xq, const float* xs, int64_t blocks) {
  __m128 acc = _mm_setzero_ps();
  for (int64_t b = 0; b < blocks; b++) {
    const __m128i d = sdot_block(_mm256_loadu_si256((const __m256i*)(row + b * Q8_BLOCK)),
                                 _mm256_loadu_si256((const __m256i*)(xq + b * Q8_BLOCK)));
    acc = _mm_fmadd_ps(_mm_cvtepi32_ps(d), _mm_set1_ps(row_scales[b] * xs[b]), acc);
  }
  return lane_sum(acc);
}
#endif

// One matrix product, for the threads that share its rows.
typedef struct {
  const void* qs;
  const void* scales;
  const float* xs;
  const int8_t* xq;
  const float* xsc;
  float* ys;
  int64_t rows, cols, n, mode;
} Product;

static void q8_rows(const Product* p, int64_t r0, int64_t r1) {
  const int64_t rows = p->rows, cols = p->cols, blocks = cols / Q8_BLOCK;
  for (int64_t r = r0; r < r1; r++) {
    const int8_t* row = (const int8_t*)p->qs + r * cols;
    const float* row_scales = (const float*)p->scales + r * blocks;
    for (int64_t t = 0; t < p->n; t++) {
      p->ys[t * rows + r] =
          p->mode == 1
              ? dot_q8_sdot(row, row_scales, p->xq + t * cols, p->xsc + t * blocks, blocks)
              : dot_q8_f32(row, row_scales, p->xs + t * cols, blocks);
    }
  }
}

#ifdef _WIN32
static void q8_chunk(const void* job, int64_t c, int64_t chunks) {
  const Product* p = (const Product*)job;
  q8_rows(p, boundary(p->rows, c, chunks), boundary(p->rows, c + 1, chunks));
}
#endif

// ys[t * rows + r] = (W xs[t])[r] for t < n, Q8 weights, xs as [n, cols].
// mode 0 keeps the inputs in float; mode 1 quantizes them into xq / xsc
// (n * cols bytes and n * cols / 32 floats of scratch) and uses sdot.
// Rows are split across threads; each row is dotted with every input while
// it is in L1, so a batch streams the weights once. n = 1 is the decode
// GEMV, and a row's result does not depend on n or on the thread split.
LAB_EXPORT void lab_gemm_q8(const int8_t* qs, const float* scales, const float* xs,
                            int8_t* xq, float* xsc, float* ys, int64_t rows, int64_t cols,
                            int64_t n, int64_t threads, int64_t mode) {
  if (mode == 1) lab_quantize_q8(xs, xq, xsc, n, cols);
  const Product p = {qs, scales, xs, xq, xsc, ys, rows, cols, n, mode};
  const int64_t workers = threads < 1 ? 1 : threads;
#ifdef __APPLE__
  dispatch_apply((size_t)workers, DISPATCH_APPLY_AUTO, ^(size_t w) {
    q8_rows(&p, boundary(rows, (int64_t)w, workers), boundary(rows, (int64_t)w + 1, workers));
  });
#else
  // Elsewhere (Android, Linux) OpenMP keeps a pool of threads between
  // calls; built without it, the pragma is ignored and this runs serially.
  // Phones mix fast and slow cores, so rows go out in small chunks to
  // whichever thread is free rather than in one equal share per thread.
  // Windows does the same with its thread pool (parallel_chunks).
  const int64_t chunks = workers == 1 ? 1 : workers * CHUNKS_PER_THREAD;
#ifdef _WIN32
  parallel_chunks(workers, chunks, q8_chunk, &p);
#else
#pragma omp parallel for num_threads((int)workers) schedule(dynamic, 1)
  for (int64_t c = 0; c < chunks; c++) {
    q8_rows(&p, boundary(rows, c, chunks), boundary(rows, c + 1, chunks));
  }
#endif
#endif
}

// The single-vector form used by the stage 5a benchmark.
LAB_EXPORT void lab_gemv_q8(const int8_t* qs, const float* scales, const float* x,
                            int8_t* xq, float* xs, float* y, int64_t rows, int64_t cols,
                            int64_t threads, int64_t mode) {
  lab_gemm_q8(qs, scales, x, xq, xs, y, rows, cols, 1, threads, mode);
}

// ---------------------------------------------------------------- vision
// Each chunk owns disjoint output rows. The Dart caller supplies the same
// raster-to-token permutation as the reference encoder.
static void vision_parallel(int64_t threads, int64_t tasks, VisionChunk fn, const void* job) {
  if (threads <= 1 || tasks <= 1) {
    fn(job, 0, 1);
    return;
  }
  const int64_t workers = threads < tasks ? threads : tasks;
#ifdef __APPLE__
  dispatch_apply((size_t)workers, DISPATCH_APPLY_AUTO, ^(size_t w) {
    fn(job, (int64_t)w, workers);
  });
#else
  const int64_t runs = workers * CHUNKS_PER_THREAD;
  const int64_t chunks = runs < tasks ? runs : tasks;
#ifdef _WIN32
  parallel_chunks(workers, chunks, fn, job);
#else
#pragma omp parallel for num_threads((int)workers) schedule(dynamic, 1)
  for (int64_t c = 0; c < chunks; c++) fn(job, c, chunks);
#endif
#endif
}

typedef struct {
  const float *x, *weight;
  float* out;
  int64_t n, width;
  double eps;
} VisionNorm;

static void vision_norm_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionNorm* p = (const VisionNorm*)job;
  const int64_t end = p->n * (chunk + 1) / chunks;
  for (int64_t i = p->n * chunk / chunks; i < end; i++) {
    const float* x = p->x + i * p->width;
    float* out = p->out + i * p->width;
    // Match ops.dart: accumulate in double, then round before weighting.
    double sum = 0.0;
    for (int64_t j = 0; j < p->width; j++) sum += (double)x[j] * x[j];
    const double scale = 1.0 / sqrt(sum / (double)p->width + p->eps);
    for (int64_t j = 0; j < p->width; j++) {
      out[j] = (float)(x[j] * scale) * p->weight[j];
    }
  }
}

LAB_EXPORT void lab_vision_rms_norm(const float* x, const float* weight, float* out,
                                    int64_t n, int64_t width, double eps, int64_t threads) {
  const VisionNorm job = {x, weight, out, n, width, eps};
  vision_parallel(threads, n, vision_norm_chunk, &job);
}

typedef struct {
  float* x;
  const float* table;
  int64_t n, heads, width;
} VisionRope;

static void vision_rope_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionRope* p = (const VisionRope*)job;
  const int64_t half = p->width / 2;
  const int64_t end = p->n * (chunk + 1) / chunks;
  for (int64_t t = p->n * chunk / chunks; t < end; t++) {
    const float* cosines = p->table + t * p->width;
    const float* sines = cosines + half;
    for (int64_t h = 0; h < p->heads; h++) {
      float* row = p->x + (t * p->heads + h) * p->width;
      for (int64_t j = 0; j < half; j++) {
        const double a = row[j], b = row[j + half];
        const double c = cosines[j], s = sines[j];
        row[j] = (float)(a * c - b * s);
        row[j + half] = (float)(b * c + a * s);
      }
    }
  }
}

LAB_EXPORT void lab_vision_rope(float* x, const float* table, int64_t n, int64_t heads,
                                int64_t width, int64_t threads) {
  const VisionRope job = {x, table, n, heads, width};
  vision_parallel(threads, n, vision_rope_chunk, &job);
}

typedef struct {
  const float *x, *weight, *bias;
  float* out;
  int64_t n, width;
  double eps;
} VisionLayerNorm;

static void vision_layer_norm_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionLayerNorm* p = (const VisionLayerNorm*)job;
  const int64_t end = p->n * (chunk + 1) / chunks;
  for (int64_t i = p->n * chunk / chunks; i < end; i++) {
    const float* row = p->x + i * p->width;
    float* out = p->out + i * p->width;
    // Preserve the two ordered double reductions and round only at the store.
    double mean = 0.0, variance = 0.0;
    for (int64_t j = 0; j < p->width; j++) mean += row[j];
    mean /= p->width;
    for (int64_t j = 0; j < p->width; j++) {
      const double d = row[j] - mean;
      variance += d * d;
    }
    const double scale = 1.0 / sqrt(variance / p->width + p->eps);
    for (int64_t j = 0; j < p->width; j++) {
      out[j] = (float)((row[j] - mean) * scale * p->weight[j] + p->bias[j]);
    }
  }
}

LAB_EXPORT void lab_vision_layer_norm(const float* x, const float* weight, const float* bias,
                                      float* out, int64_t n, int64_t width, double eps,
                                      int64_t threads) {
  const VisionLayerNorm job = {x, weight, bias, out, n, width, eps};
  vision_parallel(threads, n, vision_layer_norm_chunk, &job);
}

typedef struct {
  float* x;
  int64_t count;
} VisionGelu;

static void vision_gelu_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionGelu* p = (const VisionGelu*)job;
  const int64_t end = p->count * (chunk + 1) / chunks;
  for (int64_t i = p->count * chunk / chunks; i < end; i++) {
    // Same Abramowitz-Stegun 7.1.26 approximation as vision_encoder.dart.
    const double v = p->x[i];
    const double x = fabs(v / 1.4142135623730951);
    const double t = 1.0 / (1.0 + 0.3275911 * x);
    const double polynomial = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                                 - 0.284496736) * t + 0.254829592) * t);
    const double result = 1.0 - polynomial * exp(-x * x);
    p->x[i] = (float)(0.5 * v * (1.0 + (v < 0 ? -result : result)));
  }
}

LAB_EXPORT void lab_vision_gelu(float* x, int64_t count, int64_t threads) {
  const VisionGelu job = {x, count};
  vision_parallel(threads, (count + 1023) / 1024, vision_gelu_chunk, &job);
}

// Keep the four lanes and separate multiply/add of matmul.dart's gemm.
#ifdef LAB_NEON
typedef float32x4_t PatchVec;
static inline PatchVec patch_load(const float* p) { return vld1q_f32(p); }
static inline PatchVec patch_add(PatchVec sum, PatchVec w, PatchVec x) {
  return vaddq_f32(sum, vmulq_f32(w, x));
}
#else
typedef __m128 PatchVec;
static inline PatchVec patch_load(const float* p) { return _mm_loadu_ps(p); }
static inline PatchVec patch_add(PatchVec sum, PatchVec w, PatchVec x) {
  return _mm_add_ps(sum, _mm_mul_ps(w, x));
}
#endif

typedef struct {
  const float *x, *weight;
  float* out;
  int64_t blocks, rows, cols;
} VisionPatch;

static void vision_patch_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionPatch* p = (const VisionPatch*)job;
  const int64_t rows = p->rows, cols = p->cols;
  const int64_t end = p->blocks * (chunk + 1) / chunks;
  for (int64_t block = p->blocks * chunk / chunks; block < end; block++) {
    const int64_t t = 4 * block;
    for (int64_t r = 0; r < rows; r += 2) {
      PatchVec sums[2][4] = {0};
      for (int64_t j = 0; j < cols; j += 4) {
        const PatchVec a = patch_load(p->weight + r * cols + j);
        const PatchVec b = patch_load(p->weight + (r + 1) * cols + j);
        for (int i = 0; i < 4; i++) {
          const PatchVec x = patch_load(p->x + (t + i) * cols + j);
          sums[0][i] = patch_add(sums[0][i], a, x);
          sums[1][i] = patch_add(sums[1][i], b, x);
        }
      }
      for (int i = 0; i < 4; i++) {
        p->out[(t + i) * rows + r] = lane_sum(sums[0][i]);
        p->out[(t + i) * rows + r + 1] = lane_sum(sums[1][i]);
      }
    }
  }
}

LAB_EXPORT void lab_vision_patch(const float* x, const float* weight, float* out,
                                 int64_t n, int64_t rows, int64_t cols, int64_t threads) {
  const int64_t blocks = rows % 2 == 0 ? n / 4 : 0;
  if (blocks > 0) {
    const VisionPatch job = {x, weight, out, blocks, rows, cols};
    vision_parallel(threads, blocks, vision_patch_chunk, &job);
  }
  // Dart gemm uses gemv's eight accumulators for the tail and all odd-row products.
  for (int64_t t = 4 * blocks; t < n; t++) {
    gemv_rows(weight, x + t * cols, out + t * rows, 0, rows, cols);
  }
}

typedef struct {
  float* gate;
  const float* up;
  int64_t count;
} VisionGate;

static void vision_gate_scalar(float* gate, const float* up, int64_t count) {
  for (int64_t i = 0; i < count; i++) {
    const double x = gate[i];
    // Dart stores the SiLU in a Float32List before multiplying by up.
    const float silu = (float)(x / (1.0 + exp(-x)));
    gate[i] = up ? silu * up[i] : silu;
  }
}

#ifdef __APPLE__
// For a normal float32 result, rounding discards 29 low bits of the
// binary64 significand. Guard both sides of the halfway point because
// vvexp and scalar exp can differ in their last bits.
static inline int vision_gate_near_midpoint(double value) {
  const uint64_t step = UINT64_C(1) << (DBL_MANT_DIG - FLT_MANT_DIG);
  const uint64_t margin = 128;  // binary64 ULPs
  uint64_t bits;
  memcpy(&bits, &value, sizeof(bits));
  const uint64_t tail = bits & (step - 1);
  return (tail >= step / 2 - margin) & (tail <= step / 2 + margin);
}
#endif

static void vision_gate_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionGate* g = (const VisionGate*)job;
  const int64_t begin = g->count * chunk / chunks;
  const int64_t end = g->count * (chunk + 1) / chunks;
#ifdef __APPLE__
  // Keep scratch local to each worker and decide once per tile so the
  // division and final float32 multiply can both be vectorized.
  enum { TILE = 256 };
  double input[TILE], result[TILE];
  for (int64_t start = begin; start < end; start += TILE) {
    const int count = end - start < TILE ? (int)(end - start) : TILE;
    float* gate = g->gate + start;
    const float* up = g->up ? g->up + start : NULL;
    int retry = 0;
    for (int i = 0; i < count; i++) {
      input[i] = -(double)gate[i];
      retry |= !(fabs(input[i]) <= 80.0);
    }
    if (!retry) {
      vvexp(result, input, &count);
      for (int i = 0; i < count; i++) {
        const double y = -input[i] / (1.0 + result[i]);
        result[i] = y;
        retry |= vision_gate_near_midpoint(y) | ((fabs(y) < FLT_MIN) & (y != 0.0));
      }
    }
    if (retry) {
      vision_gate_scalar(gate, up, count);
    } else if (up) {
      for (int i = 0; i < count; i++) gate[i] = (float)result[i] * up[i];
    } else {
      for (int i = 0; i < count; i++) gate[i] = (float)result[i];
    }
  }
#else
  vision_gate_scalar(g->gate + begin, g->up ? g->up + begin : NULL, end - begin);
#endif
}

// Accumulate a projection directly into the float32 residual stream.
LAB_EXPORT void lab_vision_add(float* x, const float* y, int64_t count) {
  for (int64_t i = 0; i < count; i++) x[i] += y[i];
}

LAB_EXPORT void lab_vision_silu(float* gate, const float* up, int64_t count, int64_t threads) {
  const VisionGate job = {gate, up, count};
  vision_parallel(threads, (count + 1023) / 1024, vision_gate_chunk, &job);
}

typedef struct {
  const float *bc, *kernel;
  const int32_t* tokens;
  float* out;
  int64_t height, width, channels, k;
} VisionConv;

static void vision_conv_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionConv* v = (const VisionConv*)job;
  const int64_t n = v->height * v->width, h = v->channels, k = v->k;
  const int64_t end = n * (chunk + 1) / chunks;
  // Tile channels so scratch stays bounded independently of the model.
  enum { TILE = 128 };
  for (int64_t i = n * chunk / chunks; i < end; i++) {
    const int64_t t = v->tokens[i], y = i / v->width, x = i % v->width;
    for (int64_t base = 0; base < h; base += TILE) {
      const int64_t count = h - base < TILE ? h - base : TILE;
      double sums[TILE] = {0};
      for (int64_t ky = 0; ky < k; ky++) {
        const int64_t row = y + ky - k / 2;
        if (row < 0 || row >= v->height) continue;
        for (int64_t kx = 0; kx < k; kx++) {
          const int64_t col = x + kx - k / 2;
          if (col < 0 || col >= v->width) continue;
          const int64_t src = v->tokens[row * v->width + col];
          const float* in = v->bc + src * 3 * h + base;
          for (int64_t j = 0; j < count; j++) {
            const float gated = in[j] * in[2 * h + j];
            sums[j] += (double)gated * v->kernel[((base + j) * k + ky) * k + kx];
          }
        }
      }
      for (int64_t j = 0; j < count; j++) {
        v->out[t * h + base + j] = (float)sums[j] * v->bc[t * 3 * h + h + base + j];
      }
    }
  }
}

LAB_EXPORT void lab_vision_conv(const float* bc, const float* kernel, const int32_t* tokens,
                                float* out, int64_t height, int64_t width, int64_t channels,
                                int64_t k, int64_t threads) {
  const VisionConv job = {bc, kernel, tokens, out, height, width, channels, k};
  vision_parallel(threads, height * width, vision_conv_chunk, &job);
}

static inline uint8_t clamp_u8_i32(int32_t sum, int64_t precision) {
  if (sum <= 0) return 0;
  const uint32_t v = (uint32_t)sum >> precision;
  return (uint8_t)(v > 255u ? 255u : v);
}

static inline uint8_t clamp_u8_i64(int64_t sum, int64_t precision) {
  if (sum <= 0) return 0;
  const uint64_t v = (uint64_t)sum >> precision;
  return (uint8_t)(v > 255u ? 255u : v);
}

typedef struct {
  const uint8_t* src;
  uint8_t* dst;
  const int32_t *starts, *offsets, *weights;
  int64_t height, width, out_len, precision, half;
  int use_i32;
} VisionResize;

static void vision_resize_h_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionResize* r = (const VisionResize*)job;
  const int64_t in_w = r->width, out_w = r->out_len, prec = r->precision;
  const int64_t end = r->height * (chunk + 1) / chunks;
  for (int64_t y = r->height * chunk / chunks; y < end; y++) {
    const uint8_t* src_row = r->src + y * in_w * 3;
    uint8_t* dst_row = r->dst + y * out_w * 3;
    if (r->use_i32) {
      const int32_t half = (int32_t)r->half;
      for (int64_t x = 0; x < out_w; x++) {
        const uint8_t* p = src_row + (int64_t)r->starts[x] * 3;
        const int32_t* w = r->weights + r->offsets[x];
        const int64_t count = r->offsets[x + 1] - r->offsets[x];
        int32_t s0 = half, s1 = half, s2 = half;
        for (int64_t k = 0; k < count; k++) {
          const int32_t wk = w[k];
          s0 += (int32_t)p[3 * k] * wk;
          s1 += (int32_t)p[3 * k + 1] * wk;
          s2 += (int32_t)p[3 * k + 2] * wk;
        }
        dst_row[3 * x] = clamp_u8_i32(s0, prec);
        dst_row[3 * x + 1] = clamp_u8_i32(s1, prec);
        dst_row[3 * x + 2] = clamp_u8_i32(s2, prec);
      }
    } else {
      const int64_t half = r->half;
      for (int64_t x = 0; x < out_w; x++) {
        const uint8_t* p = src_row + (int64_t)r->starts[x] * 3;
        const int32_t* w = r->weights + r->offsets[x];
        const int64_t count = r->offsets[x + 1] - r->offsets[x];
        int64_t s0 = half, s1 = half, s2 = half;
        for (int64_t k = 0; k < count; k++) {
          const int64_t wk = w[k];
          s0 += (int64_t)p[3 * k] * wk;
          s1 += (int64_t)p[3 * k + 1] * wk;
          s2 += (int64_t)p[3 * k + 2] * wk;
        }
        dst_row[3 * x] = clamp_u8_i64(s0, prec);
        dst_row[3 * x + 1] = clamp_u8_i64(s1, prec);
        dst_row[3 * x + 2] = clamp_u8_i64(s2, prec);
      }
    }
  }
}

static void vision_resize_v_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const VisionResize* r = (const VisionResize*)job;
  const int64_t row_bytes = r->width * 3, prec = r->precision;
  const int64_t end = r->out_len * (chunk + 1) / chunks;
  enum { TILE = 256 };
  for (int64_t y = r->out_len * chunk / chunks; y < end; y++) {
    const int64_t start = r->starts[y];
    const int32_t* w = r->weights + r->offsets[y];
    const int64_t count = r->offsets[y + 1] - r->offsets[y];
    uint8_t* dst_row = r->dst + y * row_bytes;
    if (r->use_i32) {
      const int32_t half = (int32_t)r->half;
      for (int64_t base = 0; base < row_bytes; base += TILE) {
        const int64_t len = row_bytes - base < TILE ? row_bytes - base : TILE;
        int32_t acc[TILE];
        for (int64_t j = 0; j < len; j++) acc[j] = half;
        for (int64_t k = 0; k < count; k++) {
          const uint8_t* row = r->src + (start + k) * row_bytes + base;
          const int32_t wk = w[k];
          for (int64_t j = 0; j < len; j++) acc[j] += (int32_t)row[j] * wk;
        }
        for (int64_t j = 0; j < len; j++) dst_row[base + j] = clamp_u8_i32(acc[j], prec);
      }
    } else {
      const int64_t half = r->half;
      for (int64_t base = 0; base < row_bytes; base += TILE) {
        const int64_t len = row_bytes - base < TILE ? row_bytes - base : TILE;
        int64_t acc[TILE];
        for (int64_t j = 0; j < len; j++) acc[j] = half;
        for (int64_t k = 0; k < count; k++) {
          const uint8_t* row = r->src + (start + k) * row_bytes + base;
          const int64_t wk = w[k];
          for (int64_t j = 0; j < len; j++) acc[j] += (int64_t)row[j] * wk;
        }
        for (int64_t j = 0; j < len; j++) dst_row[base + j] = clamp_u8_i64(acc[j], prec);
      }
    }
  }
}

// Separable fixed-point uint8 RGB resize matching vision_image.dart's exact
// integer arithmetic: horizontal (vertical == 0) maps [height, width, 3] to
// [height, out_len, 3]; vertical (vertical != 0) maps [height, width, 3] to
// [out_len, width, 3].
LAB_EXPORT void lab_vision_resize_rgb(const uint8_t* src, uint8_t* dst, const int32_t* starts,
                                      const int32_t* offsets, const int32_t* weights,
                                      int64_t height, int64_t width, int64_t out_len,
                                      int64_t precision, int64_t vertical, int64_t threads) {
  const int64_t half = precision > 0 ? (INT64_C(1) << (precision - 1)) : 0;
  int use_i32 = precision >= 0 && precision <= 30 && half <= INT32_MAX;
  for (int64_t i = 0; use_i32 && i < out_len; i++) {
    int64_t pos_sum = half, neg_sum = half;
    for (int64_t k = offsets[i]; k < offsets[i + 1]; k++) {
      const int64_t wk = weights[k];
      if (wk >= 0) {
        pos_sum += wk * 255;
      } else {
        neg_sum += wk * 255;
      }
    }
    if (pos_sum > INT32_MAX || neg_sum < INT32_MIN) use_i32 = 0;
  }
  const VisionResize job = {src,   dst,     starts,    offsets, weights,
                            height, width,  out_len,   precision, half,    use_i32};
  if (vertical) {
    vision_parallel(threads, out_len, vision_resize_v_chunk, &job);
  } else {
    vision_parallel(threads, height, vision_resize_h_chunk, &job);
  }
}

// ---------------------------------------------------------------- audio log-mel
//
// 400-point real-input FFT via 200-point complex FFT (200 = 8 * 5 * 5) in
// double precision, followed by sparse Slaney mel filter accumulation and
// (log10(max(energy, 1e-12)) + 4) / 4. Matches Lfm3AudioFrontend._extract.

static inline void fft8(const double* in_r, const double* in_i, int64_t stride, double* out_r,
                        double* out_i) {
  static const double kSqrtHalf = 0.70710678118654752440084436210485;
  const double a0r = in_r[0], a0i = in_i[0];
  const double a1r = in_r[1 * stride], a1i = in_i[1 * stride];
  const double a2r = in_r[2 * stride], a2i = in_i[2 * stride];
  const double a3r = in_r[3 * stride], a3i = in_i[3 * stride];
  const double a4r = in_r[4 * stride], a4i = in_i[4 * stride];
  const double a5r = in_r[5 * stride], a5i = in_i[5 * stride];
  const double a6r = in_r[6 * stride], a6i = in_i[6 * stride];
  const double a7r = in_r[7 * stride], a7i = in_i[7 * stride];

  // Even 4-point DFT: (a0, a2, a4, a6)
  const double et0r = a0r + a4r, et0i = a0i + a4i;
  const double et1r = a0r - a4r, et1i = a0i - a4i;
  const double et2r = a2r + a6r, et2i = a2i + a6i;
  const double et3r = a2r - a6r, et3i = a2i - a6i;
  const double e0r = et0r + et2r, e0i = et0i + et2i;
  const double e2r = et0r - et2r, e2i = et0i - et2i;
  const double e1r = et1r + et3i, e1i = et1i - et3r;
  const double e3r = et1r - et3i, e3i = et1i + et3r;

  // Odd 4-point DFT: (a1, a3, a5, a7)
  const double ot0r = a1r + a5r, ot0i = a1i + a5i;
  const double ot1r = a1r - a5r, ot1i = a1i - a5i;
  const double ot2r = a3r + a7r, ot2i = a3i + a7i;
  const double ot3r = a3r - a7r, ot3i = a3i - a7i;
  const double o0r = ot0r + ot2r, o0i = ot0i + ot2i;
  const double o2r = ot0r - ot2r, o2i = ot0i - ot2i;
  const double o1r = ot1r + ot3i, o1i = ot1i - ot3r;
  const double o3r = ot1r - ot3i, o3i = ot1i + ot3r;

  // Combine with W_8^k = exp(-i * pi * k / 4)
  out_r[0] = e0r + o0r;
  out_i[0] = e0i + o0i;
  out_r[4] = e0r - o0r;
  out_i[4] = e0i - o0i;

  const double w1r = kSqrtHalf * (o1r + o1i);
  const double w1i = kSqrtHalf * (o1i - o1r);
  out_r[1] = e1r + w1r;
  out_i[1] = e1i + w1i;
  out_r[5] = e1r - w1r;
  out_i[5] = e1i - w1i;

  const double w2r = o2i;
  const double w2i = -o2r;
  out_r[2] = e2r + w2r;
  out_i[2] = e2i + w2i;
  out_r[6] = e2r - w2r;
  out_i[6] = e2i - w2i;

  const double w3r = kSqrtHalf * (o3i - o3r);
  const double w3i = kSqrtHalf * (-o3r - o3i);
  out_r[3] = e3r + w3r;
  out_i[3] = e3i + w3i;
  out_r[7] = e3r - w3r;
  out_i[7] = e3i - w3i;
}

static inline void fft5(const double* in_r, const double* in_i, int64_t stride, double* out_r,
                        double* out_i) {
  static const double kC1 = 0.30901699437494742410229341718282;
  static const double kC2 = -0.80901699437494742410229341718282;
  static const double kS1 = 0.95105651629515357211643933337938;
  static const double kS2 = 0.58778525229247312916870595463907;
  const double v0r = in_r[0], v0i = in_i[0];
  const double v1r = in_r[1 * stride], v1i = in_i[1 * stride];
  const double v2r = in_r[2 * stride], v2i = in_i[2 * stride];
  const double v3r = in_r[3 * stride], v3i = in_i[3 * stride];
  const double v4r = in_r[4 * stride], v4i = in_i[4 * stride];

  const double t1r = v1r + v4r, t1i = v1i + v4i;
  const double t2r = v2r + v3r, t2i = v2i + v3i;
  const double d1r = v1r - v4r, d1i = v1i - v4i;
  const double d2r = v2r - v3r, d2i = v2i - v3i;

  out_r[0] = v0r + t1r + t2r;
  out_i[0] = v0i + t1i + t2i;

  const double m1r = v0r + kC1 * t1r + kC2 * t2r;
  const double m1i = v0i + kC1 * t1i + kC2 * t2i;
  const double m2r = v0r + kC2 * t1r + kC1 * t2r;
  const double m2i = v0i + kC2 * t1i + kC1 * t2i;

  const double u1r = kS1 * d1i + kS2 * d2i;
  const double u1i = -(kS1 * d1r + kS2 * d2r);
  const double u2r = kS2 * d1i - kS1 * d2i;
  const double u2i = -(kS2 * d1r - kS1 * d2r);

  out_r[1] = m1r + u1r;
  out_i[1] = m1i + u1i;
  out_r[4] = m1r - u1r;
  out_i[4] = m1i - u1i;
  out_r[2] = m2r + u2r;
  out_i[2] = m2i + u2i;
  out_r[3] = m2r - u2r;
  out_i[3] = m2i - u2i;
}

typedef struct {
  const float *pcm, *window, *filter_weights;
  const int32_t *filter_starts, *filter_offsets;
  const double *tw_cos, *tw_sin;
  float* out;
  int64_t pcm_len, frames, mel_bins, hop_size;
} AudioLogMel;

static void audio_log_mel_chunk(const void* job, int64_t chunk, int64_t chunks) {
  const AudioLogMel* a = (const AudioLogMel*)job;
  const int64_t end = a->frames * (chunk + 1) / chunks;
  const double *tw_cos = a->tw_cos, *tw_sin = a->tw_sin;
  double zr[200], zi[200], t1r[200], t1i[200], t2r[200], t2i[200];
  float power[201];
  for (int64_t t = a->frames * chunk / chunks; t < end; t++) {
    const int64_t base = t * a->hop_size;
    for (int64_t n = 0; n < 200; n++) {
      const int64_t s0 = base + 2 * n;
      const int64_t s1 = s0 + 1;
      const float x0 = s0 < a->pcm_len ? a->pcm[s0] * a->window[2 * n] : 0.0f;
      const float x1 = s1 < a->pcm_len ? a->pcm[s1] * a->window[2 * n + 1] : 0.0f;
      zr[n] = (double)x0;
      zi[n] = (double)x1;
    }

    // Stage 1: 25 radix-8 DFTs across stride 25, then W_200^(C * n0).
    for (int64_t n0 = 0; n0 < 25; n0++) {
      double ur[8], ui[8];
      fft8(zr + n0, zi + n0, 25, ur, ui);
      t1r[n0 * 8] = ur[0];
      t1i[n0 * 8] = ui[0];
      for (int64_t c = 1; c < 8; c++) {
        const int64_t idx = ((c * n0) % 200) * 2;
        const double wr = tw_cos[idx], wi = -tw_sin[idx];
        t1r[n0 * 8 + c] = ur[c] * wr - ui[c] * wi;
        t1i[n0 * 8 + c] = ur[c] * wi + ui[c] * wr;
      }
    }

    // Stage 2: 40 radix-5 DFTs across b (stride 40 in t1), then W_25^(B * a).
    for (int64_t a_idx = 0; a_idx < 5; a_idx++) {
      for (int64_t c = 0; c < 8; c++) {
        double vr[5], vi[5];
        fft5(t1r + a_idx * 8 + c, t1i + a_idx * 8 + c, 40, vr, vi);
        t2r[c * 5 + a_idx] = vr[0];
        t2i[c * 5 + a_idx] = vi[0];
        for (int64_t b = 1; b < 5; b++) {
          const int64_t idx = ((b * a_idx * 8) % 200) * 2;
          const double wr = tw_cos[idx], wi = -tw_sin[idx];
          const int64_t dst = (b * 8 + c) * 5 + a_idx;
          t2r[dst] = vr[b] * wr - vi[b] * wi;
          t2i[dst] = vr[b] * wi + vi[b] * wr;
        }
      }
    }

    // Stage 3: 40 radix-5 DFTs across a (contiguous in t2), writing Z[C + 8*B + 40*A].
    for (int64_t b = 0; b < 5; b++) {
      for (int64_t c = 0; c < 8; c++) {
        double wr[5], wi[5];
        const int64_t src = (b * 8 + c) * 5;
        fft5(t2r + src, t2i + src, 1, wr, wi);
        for (int64_t a_idx = 0; a_idx < 5; a_idx++) {
          const int64_t k = c + 8 * b + 40 * a_idx;
          zr[k] = wr[a_idx];
          zi[k] = wi[a_idx];
        }
      }
    }

    // Unpack 200-point complex Z into 201 real-DFT power spectrum bins.
    const double dc = zr[0] + zi[0];
    const double nyq = zr[0] - zi[0];
    power[0] = (float)(dc * dc);
    power[200] = (float)(nyq * nyq);
    power[100] = (float)(zr[100] * zr[100] + zi[100] * zi[100]);
    for (int64_t k = 1; k < 100; k++) {
      const int64_t k2 = 200 - k;
      const double ar = zr[k], ai = zi[k];
      const double br = zr[k2], bi = -zi[k2];
      const double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
      const double or_ = 0.5 * (ai - bi), oi = -0.5 * (ar - br);
      const double wr = tw_cos[k], wi = -tw_sin[k];
      const double tr = wr * or_ - wi * oi;
      const double ti = wr * oi + wi * or_;
      const double xkr = er + tr, xki = ei + ti;
      const double x2r = er - tr, x2i = ei - ti;
      power[k] = (float)(xkr * xkr + xki * xki);
      power[k2] = (float)(x2r * x2r + x2i * x2i);
    }

    for (int64_t m = 0; m < a->mel_bins; m++) {
      const int64_t start = a->filter_starts[m];
      const int64_t lo = a->filter_offsets[m];
      const int64_t count = a->filter_offsets[m + 1] - lo;
      const float* w = a->filter_weights + lo;
      double energy = 0.0;
      for (int64_t j = 0; j < count; j++) {
        energy += (double)w[j] * (double)power[start + j];
      }
      const double log_val = energy <= 1e-12 ? -12.0 : log10(energy);
      a->out[m * a->frames + t] = (float)((log_val + 4.0) * 0.25);
    }
  }
}

LAB_EXPORT void lab_audio_log_mel(const float* pcm, int64_t pcm_len, const float* window,
                                  const int32_t* filter_starts, const int32_t* filter_offsets,
                                  const float* filter_weights, float* out, int64_t frames,
                                  int64_t mel_bins, int64_t hop_size, int64_t threads) {
  if (frames <= 0 || mel_bins <= 0) return;
  static const double kTwoPi = 6.283185307179586476925286766559;
  double tw_cos[400], tw_sin[400];
  for (int64_t i = 0; i < 400; i++) {
    const double angle = kTwoPi * (double)i / 400.0;
    tw_cos[i] = cos(angle);
    tw_sin[i] = sin(angle);
  }
  const AudioLogMel job = {pcm,      window,   filter_weights, filter_starts, filter_offsets,
                           tw_cos,   tw_sin,   out,            pcm_len,       frames,
                           mel_bins, hop_size};
  if (frames < 16 || threads <= 1) {
    audio_log_mel_chunk(&job, 0, 1);
  } else {
    vision_parallel(threads, frames, audio_log_mel_chunk, &job);
  }
}

// ---------------------------------------------------------------- attention
//
// Grouped-query attention for a chunk of n tokens at positions
// pos0 .. pos0 + n - 1, after QK-norm and RoPE (done in Dart):
//
//   q      [n, heads * hd]
//   keys   [>= pos0 + n, kv_heads * hd]   the KV cache, already holding
//   values [>= pos0 + n, kv_heads * hd]   this chunk's rows
//   gate   [n, heads]                      pre-sigmoid output gate
//   out    [n, heads * hd]
//
// Query head h reads KV head h / (heads / kv_heads). window > 0 keeps the
// current token and the window - 1 before it (sliding layers); 0 is full
// causal attention. Every (token, head) pair is independent, so the pairs
// are split across threads. Scores and the softmax are float32, as in the
// float32 reference.

#ifdef LAB_NEON
static float dot_hd(const float* a, const float* b, int64_t hd) {
  float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
  }
  float s = lane_sum(vaddq_f32(acc0, acc1));
  for (; d < hd; d++) s += a[d] * b[d];
  return s;
}
#else
// The low half of acc is NEON's acc0, the high half acc1.
static float dot_hd(const float* a, const float* b, int64_t hd) {
  __m256 acc = _mm256_setzero_ps();
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
  }
  float s = lane_sum(_mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1)));
  for (; d < hd; d++) s += a[d] * b[d];
  return s;
}
#endif

static void attend_one(const float* q, const float* keys, const float* values,
                       const float* gate, float* out, float* scores, int64_t t,
                       int64_t h, int64_t pos0, int64_t heads, int64_t kv_heads,
                       int64_t hd, int64_t window) {
  const int64_t q_dim = heads * hd, kv_dim = kv_heads * hd;
  const int64_t pos = pos0 + t;
  const int64_t start = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
  const int64_t kvo = (h / (heads / kv_heads)) * hd;
  const float* qv = q + t * q_dim + h * hd;
  const float scale = 1.0f / sqrtf((float)hd);
  float max = -INFINITY;
  for (int64_t s = start; s <= pos; s++) {
    const float v = dot_hd(qv, keys + s * kv_dim + kvo, hd) * scale;
    scores[s - start] = v;
    if (v > max) max = v;
  }
  float sum = 0.0f;
  for (int64_t s = start; s <= pos; s++) {
    const float e = expf(scores[s - start] - max);
    scores[s - start] = e;
    sum += e;
  }
  const float g = gate ? 1.0f / (1.0f + expf(-gate[t * heads + h])) / sum : 1.0f / sum;
  float* o = out + t * q_dim + h * hd;
#ifdef LAB_NEON
  for (int64_t d = 0; d < hd; d += 4) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t s = start; s <= pos; s++) {
      acc = vfmaq_n_f32(acc, vld1q_f32(values + s * kv_dim + kvo + d), scores[s - start]);
    }
    vst1q_f32(o + d, vmulq_n_f32(acc, g));
  }
#else
  // Every lane sums on its own, so eight at a time give NEON's four.
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    __m256 acc = _mm256_setzero_ps();
    for (int64_t s = start; s <= pos; s++) {
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(values + s * kv_dim + kvo + d),
                            _mm256_set1_ps(scores[s - start]), acc);
    }
    _mm256_storeu_ps(o + d, _mm256_mul_ps(acc, _mm256_set1_ps(g)));
  }
  for (; d < hd; d += 4) {
    __m128 acc = _mm_setzero_ps();
    for (int64_t s = start; s <= pos; s++) {
      acc = _mm_fmadd_ps(_mm_loadu_ps(values + s * kv_dim + kvo + d),
                         _mm_set1_ps(scores[s - start]), acc);
    }
    _mm_storeu_ps(o + d, _mm_mul_ps(acc, _mm_set1_ps(g)));
  }
#endif
}

#ifdef _WIN32
typedef struct {
  const float *q, *keys, *values, *gate;
  float* out;
  int64_t tasks, longest, pos0, heads, kv_heads, hd, window;
} Attention;

static void attention_chunk(const void* job, int64_t c, int64_t chunks) {
  const Attention* a = (const Attention*)job;
  float* scores = (float*)malloc((size_t)a->longest * sizeof(float));
  for (int64_t k = a->tasks * c / chunks; k < a->tasks * (c + 1) / chunks; k++) {
    attend_one(a->q, a->keys, a->values, a->gate, a->out, scores, k / a->heads, k % a->heads,
               a->pos0, a->heads, a->kv_heads, a->hd, a->window);
  }
  free(scores);
}
#endif

LAB_EXPORT void lab_attention(const float* q, const float* keys, const float* values,
                              const float* gate, float* out, int64_t n, int64_t pos0,
                              int64_t heads, int64_t kv_heads, int64_t hd, int64_t window,
                              int64_t threads) {
  const int64_t tasks = n * heads;
  const int64_t workers = threads < 1 ? 1 : (threads > tasks ? tasks : threads);
  const int64_t longest = pos0 + n;
#ifdef _WIN32
  // Runs of (token, head) tasks to whichever thread is free, each run with
  // one scores buffer (see lab_gemm_q8).
  const Attention a = {q,     keys,    values, gate,     out, tasks,
                       longest, pos0, heads,  kv_heads, hd,  window};
  const int64_t runs = workers * CHUNKS_PER_THREAD;
  parallel_chunks(workers, runs < tasks ? runs : tasks, attention_chunk, &a);
#elif defined(__APPLE__)
  dispatch_apply((size_t)workers, DISPATCH_APPLY_AUTO, ^(size_t w) {
    float* scores = (float*)malloc((size_t)longest * sizeof(float));
    for (int64_t k = tasks * (int64_t)w / workers; k < tasks * ((int64_t)w + 1) / workers; k++) {
      attend_one(q, keys, values, gate, out, scores, k / heads, k % heads, pos0,
                 heads, kv_heads, hd, window);
    }
    free(scores);
  });
#else
  // One (token, head) task at a time to whichever thread is free (see
  // lab_gemm_q8).
#pragma omp parallel num_threads((int)workers)
  {
    float* scores = (float*)malloc((size_t)longest * sizeof(float));
#pragma omp for schedule(dynamic, 1)
    for (int64_t k = 0; k < tasks; k++) {
      attend_one(q, keys, values, gate, out, scores, k / heads, k % heads, pos0,
                 heads, kv_heads, hd, window);
    }
    free(scores);
  }
#endif
}

// ------------------------------------------------- Split attention
//
// lab_attention above gives each (token, query head) one thread that walks
// every key: a token decoded deep into a conversation is a few long tasks,
// and the query heads of a KV head each read it. lab_attention_split gives
// each (token, KV head, block of `block` keys) a task that scores the block
// against every query head of the group, so each key and value row is read
// once, and keeps per block and query head the unnormalized weighted sum of
// values, the block's largest score and the sum of its exponentials. A
// second pass rescales the blocks to their common largest score (the
// flash-decoding merge) and applies the gate. The sums run in another order
// than lab_attention's, so results differ in the last bits. Query heads per
// KV head at most SPLIT_GROUP, hd at most SPLIT_HD, block at most
// SPLIT_BLOCK, all checked by the caller.
//
// The _f16 kernels read a cache of IEEE half-precision bit patterns
// (lab_f32_to_f16 writes them), widened to float32 as they are read; all
// arithmetic stays float32.

#define SPLIT_GROUP 8
#define SPLIT_HD 256
#define SPLIT_BLOCK 512

typedef struct {
  const float* q;
  const void *keys, *values;  // float, or uint16_t halves with `half`
  const float* gate;
  float *out, *partials;
  int64_t n, pos0, heads, kv_heads, hd, window, block, blocks, half;
} Split;

// Half-precision rows. hd is a multiple of 4.
#ifdef LAB_NEON
static inline float32x4_t load4_f16(const uint16_t* p) {
  return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
}

// dot_hd's order, with b widened from halves.
static float dot_hd_f16(const float* a, const uint16_t* b, int64_t hd) {
  float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), load4_f16(b + d));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), load4_f16(b + d + 4));
  }
  for (; d < hd; d += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), load4_f16(b + d));
  return lane_sum(vaddq_f32(acc0, acc1));
}

static inline void axpy_hd_f16(float* acc, const uint16_t* v, float w, int64_t hd) {
  for (int64_t d = 0; d < hd; d += 4) {
    vst1q_f32(acc + d, vfmaq_n_f32(vld1q_f32(acc + d), load4_f16(v + d), w));
  }
}
#else
static inline __m128 load4_f16(const uint16_t* p) {
  return _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p));
}

static float dot_hd_f16(const float* a, const uint16_t* b, int64_t hd) {
  __m256 acc = _mm256_setzero_ps();
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),
                          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + d))), acc);
  }
  __m128 low = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  for (; d < hd; d += 4) low = _mm_fmadd_ps(_mm_loadu_ps(a + d), load4_f16(b + d), low);
  return lane_sum(low);
}

static inline void axpy_hd_f16(float* acc, const uint16_t* v, float w, int64_t hd) {
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    _mm256_storeu_ps(acc + d,
                     _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(v + d))),
                                     _mm256_set1_ps(w), _mm256_loadu_ps(acc + d)));
  }
  for (; d < hd; d += 4) {
    _mm_storeu_ps(acc + d, _mm_fmadd_ps(load4_f16(v + d), _mm_set1_ps(w), _mm_loadu_ps(acc + d)));
  }
}
#endif

// The largest finite half: rows are clamped to it rather than becoming
// infinities, which attention would turn into NaN.
#define HALF_MAX 65504.0f

#ifdef LAB_NEON
static inline uint16x4_t to_half4(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-HALF_MAX)), vdupq_n_f32(HALF_MAX));
  return vreinterpret_u16_f16(vcvt_f16_f32(x));
}
#else
static inline __m128i to_half8(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-HALF_MAX)), _mm256_set1_ps(HALF_MAX));
  return _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
}
#endif

// dst[i] = half(src[i]), clamped to the finite halves and rounded to
// nearest even.
LAB_EXPORT void lab_f32_to_f16(const float* src, uint16_t* dst, int64_t count) {
  int64_t i = 0;
#ifdef LAB_NEON
  for (; i + 4 <= count; i += 4) vst1_u16(dst + i, to_half4(vld1q_f32(src + i)));
#else
  for (; i + 8 <= count; i += 8) {
    _mm_storeu_si128((__m128i*)(dst + i), to_half8(_mm256_loadu_ps(src + i)));
  }
#endif
  if (i < count) {
    float tail[8] = {0};
    uint16_t out[8];
    memcpy(tail, src + i, (size_t)(count - i) * sizeof(float));
#ifdef LAB_NEON
    vst1_u16(out, to_half4(vld1q_f32(tail)));
    vst1_u16(out + 4, to_half4(vld1q_f32(tail + 4)));
#else
    _mm_storeu_si128((__m128i*)out, to_half8(_mm256_loadu_ps(tail)));
#endif
    memcpy(dst + i, out, (size_t)(count - i) * sizeof(uint16_t));
  }
}

// dst[i] = float(src[i]), exactly.
LAB_EXPORT void lab_f16_to_f32(const uint16_t* src, float* dst, int64_t count) {
  int64_t i = 0;
  for (; i + 4 <= count; i += 4) {
#ifdef LAB_NEON
    vst1q_f32(dst + i, load4_f16(src + i));
#else
    _mm_storeu_ps(dst + i, load4_f16(src + i));
#endif
  }
  if (i < count) {
    uint16_t tail[4] = {0};
    float out[4];
    memcpy(tail, src + i, (size_t)(count - i) * sizeof(uint16_t));
#ifdef LAB_NEON
    vst1q_f32(out, load4_f16(tail));
#else
    _mm_storeu_ps(out, load4_f16(tail));
#endif
    memcpy(dst + i, out, (size_t)(count - i) * sizeof(float));
  }
}

// acc[0, hd) += w * v[0, hd)
static inline void axpy_hd(float* acc, const float* v, float w, int64_t hd) {
#ifdef LAB_NEON
  for (int64_t d = 0; d < hd; d += 4) {
    vst1q_f32(acc + d, vfmaq_n_f32(vld1q_f32(acc + d), vld1q_f32(v + d), w));
  }
#else
  int64_t d = 0;
  for (; d + 8 <= hd; d += 8) {
    _mm256_storeu_ps(acc + d, _mm256_fmadd_ps(_mm256_loadu_ps(v + d), _mm256_set1_ps(w),
                                              _mm256_loadu_ps(acc + d)));
  }
  for (; d < hd; d += 4) {
    _mm_storeu_ps(acc + d,
                  _mm_fmadd_ps(_mm_loadu_ps(v + d), _mm_set1_ps(w), _mm_loadu_ps(acc + d)));
  }
#endif
}

static int64_t split_start(const Split* s, int64_t pos) {
  return s->window > 0 && pos - s->window + 1 > 0 ? pos - s->window + 1 : 0;
}

// q . keys[row] and acc += w * values[row], `row` in elements.
static inline float key_dot(const Split* s, const float* q, int64_t row) {
  return s->half ? dot_hd_f16(q, (const uint16_t*)s->keys + row, s->hd)
                 : dot_hd(q, (const float*)s->keys + row, s->hd);
}

static inline void value_axpy(const Split* s, float* acc, int64_t row, float w) {
  if (s->half) {
    axpy_hd_f16(acc, (const uint16_t*)s->values + row, w, s->hd);
  } else {
    axpy_hd(acc, (const float*)s->values + row, w, s->hd);
  }
}

// Task k: token k / (kv_heads * blocks), KV head, block.
static void split_block(const Split* s, int64_t k) {
  const int64_t b = k % s->blocks, kvh = k / s->blocks % s->kv_heads;
  const int64_t t = k / s->blocks / s->kv_heads;
  const int64_t pos = s->pos0 + t, start = split_start(s, pos);
  const int64_t lo = b * s->block, count = pos - start + 1;
  if (lo >= count) return;  // past this token's keys: the merge skips it
  const int64_t here = count - lo < s->block ? count - lo : s->block;
  const int64_t g = s->heads / s->kv_heads, hd = s->hd;
  const int64_t kv_dim = s->kv_heads * hd, part = hd + 2;
  const float scale = 1.0f / sqrtf((float)hd);
  const float* qv = s->q + (t * s->heads + kvh * g) * hd;
  const int64_t row0 = (start + lo) * kv_dim + kvh * hd;
  float scores[SPLIT_GROUP][SPLIT_BLOCK];
  float max[SPLIT_GROUP], sum[SPLIT_GROUP];
  for (int64_t j = 0; j < g; j++) max[j] = -INFINITY;
  for (int64_t i = 0; i < here; i++) {
    for (int64_t j = 0; j < g; j++) {
      const float v = key_dot(s, qv + j * hd, row0 + i * kv_dim) * scale;
      scores[j][i] = v;
      if (v > max[j]) max[j] = v;
    }
  }
  for (int64_t j = 0; j < g; j++) {
    float total = 0.0f;
    for (int64_t i = 0; i < here; i++) {
      const float e = expf(scores[j][i] - max[j]);
      scores[j][i] = e;
      total += e;
    }
    sum[j] = total;
  }
  float acc[SPLIT_GROUP][SPLIT_HD];
  for (int64_t j = 0; j < g; j++) memset(acc[j], 0, (size_t)hd * sizeof(float));
  for (int64_t i = 0; i < here; i++) {
    for (int64_t j = 0; j < g; j++) value_axpy(s, acc[j], row0 + i * kv_dim, scores[j][i]);
  }
  for (int64_t j = 0; j < g; j++) {
    float* p = s->partials + ((t * s->heads + kvh * g + j) * s->blocks + b) * part;
    memcpy(p, acc[j], (size_t)hd * sizeof(float));
    p[hd] = max[j];
    p[hd + 1] = sum[j];
  }
}

// Task k: token k / heads, query head k % heads.
static void split_merge(const Split* s, int64_t k) {
  const int64_t t = k / s->heads, h = k % s->heads, hd = s->hd, part = hd + 2;
  const int64_t pos = s->pos0 + t;
  const int64_t used = (pos - split_start(s, pos) + s->block) / s->block;
  const float* p = s->partials + k * s->blocks * part;
  float m = -INFINITY;
  for (int64_t b = 0; b < used; b++) {
    if (p[b * part + hd] > m) m = p[b * part + hd];
  }
  float sum = 0.0f;
  float* o = s->out + k * hd;
  memset(o, 0, (size_t)hd * sizeof(float));
  for (int64_t b = 0; b < used; b++) {
    const float f = expf(p[b * part + hd] - m);
    sum += p[b * part + hd + 1] * f;
    axpy_hd(o, p + b * part, f, hd);
  }
  const float g =
      s->gate ? 1.0f / (1.0f + expf(-s->gate[t * s->heads + h])) / sum : 1.0f / sum;
  for (int64_t d = 0; d < hd; d++) o[d] *= g;
}

typedef void (*SplitTask)(const Split*, int64_t);

typedef struct {
  const Split* s;
  SplitTask fn;
} SplitJob;

#ifdef _WIN32
static void split_chunk(const void* job, int64_t c, int64_t chunks) {
  (void)chunks;
  const SplitJob* j = (const SplitJob*)job;
  j->fn(j->s, c);
}
#endif

// Runs fn on tasks 0, ..., tasks - 1 over `threads` threads, one task at a
// time to whichever thread is free.
static void split_run(const Split* s, SplitTask fn, int64_t tasks, int64_t threads) {
  const int64_t workers = threads < 1 ? 1 : (threads > tasks ? tasks : threads);
#ifdef _WIN32
  const SplitJob j = {s, fn};
  parallel_chunks(workers, tasks, split_chunk, &j);
#elif defined(__APPLE__)
  __block int64_t next = 0;
  dispatch_apply((size_t)workers, DISPATCH_APPLY_AUTO, ^(size_t w) {
    (void)w;
    for (int64_t k; (k = __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED)) < tasks;) fn(s, k);
  });
#else
#pragma omp parallel for num_threads((int)workers) schedule(dynamic, 1)
  for (int64_t k = 0; k < tasks; k++) fn(s, k);
#endif
}

// Task k: token k / heads, query head k % heads, over every key it sees,
// SPLIT_BLOCK keys at a time with a running maximum (online softmax), so
// that no scores row of the whole context is needed. The whole kernel of a
// half cache.
static void whole_f16(const Split* s, int64_t k) {
  const int64_t t = k / s->heads, h = k % s->heads, hd = s->hd;
  const int64_t kv_dim = s->kv_heads * hd, kvo = (h / (s->heads / s->kv_heads)) * hd;
  const int64_t pos = s->pos0 + t, start = split_start(s, pos);
  const float scale = 1.0f / sqrtf((float)hd);
  const float* qv = s->q + k * hd;
  float scores[SPLIT_BLOCK], acc[SPLIT_HD];
  memset(acc, 0, (size_t)hd * sizeof(float));
  float m = -INFINITY, sum = 0.0f;
  for (int64_t lo = start; lo <= pos; lo += SPLIT_BLOCK) {
    const int64_t here = pos + 1 - lo < SPLIT_BLOCK ? pos + 1 - lo : SPLIT_BLOCK;
    float bm = m;
    for (int64_t i = 0; i < here; i++) {
      scores[i] = key_dot(s, qv, (lo + i) * kv_dim + kvo) * scale;
      if (scores[i] > bm) bm = scores[i];
    }
    if (bm > m) {
      // Rescale what came before to the new maximum (0 before any key).
      const float f = expf(m - bm);
      sum *= f;
      for (int64_t d = 0; d < hd; d++) acc[d] *= f;
      m = bm;
    }
    for (int64_t i = 0; i < here; i++) {
      const float e = expf(scores[i] - m);
      sum += e;
      value_axpy(s, acc, (lo + i) * kv_dim + kvo, e);
    }
  }
  const float g =
      s->gate ? 1.0f / (1.0f + expf(-s->gate[t * s->heads + h])) / sum : 1.0f / sum;
  float* o = s->out + k * hd;
  for (int64_t d = 0; d < hd; d++) o[d] = acc[d] * g;
}

// lab_attention over a half cache; hd at most SPLIT_HD.
LAB_EXPORT void lab_attention_f16(const float* q, const uint16_t* keys, const uint16_t* values,
                                  const float* gate, float* out, int64_t n, int64_t pos0,
                                  int64_t heads, int64_t kv_heads, int64_t hd, int64_t window,
                                  int64_t threads) {
  const Split s = {q,     keys, values, gate, out, NULL, n, pos0, heads,
                   kv_heads, hd, window, 0,    0,   1};
  split_run(&s, whole_f16, n * heads, threads);
}

static void attention_split(const float* q, const void* keys, const void* values,
                            const float* gate, float* out, int64_t n, int64_t pos0,
                            int64_t heads, int64_t kv_heads, int64_t hd, int64_t window,
                            int64_t block, int64_t threads, int64_t half) {
  const int64_t last = pos0 + n - 1;
  const int64_t seen = window > 0 && last >= window ? window : last + 1;
  const int64_t blocks = (seen + block - 1) / block;
  float* partials = (float*)malloc((size_t)(n * heads * blocks * (hd + 2)) * sizeof(float));
  if (partials == NULL) {
    // Out of memory: the whole kernels need no partials.
    if (half) {
      lab_attention_f16(q, keys, values, gate, out, n, pos0, heads, kv_heads, hd, window,
                        threads);
    } else {
      lab_attention(q, keys, values, gate, out, n, pos0, heads, kv_heads, hd, window, threads);
    }
    return;
  }
  const Split s = {q,     keys,  values,   gate, out,    partials, n,      pos0,
                   heads, kv_heads, hd, window, block, blocks,   half};
  split_run(&s, split_block, n * kv_heads * blocks, threads);
  split_run(&s, split_merge, n * heads, threads);
  free(partials);
}

LAB_EXPORT void lab_attention_split_f16(const float* q, const uint16_t* keys,
                                        const uint16_t* values, const float* gate, float* out,
                                        int64_t n, int64_t pos0, int64_t heads, int64_t kv_heads,
                                        int64_t hd, int64_t window, int64_t block,
                                        int64_t threads) {
  attention_split(q, keys, values, gate, out, n, pos0, heads, kv_heads, hd, window, block,
                  threads, 1);
}

LAB_EXPORT void lab_attention_split(const float* q, const float* keys, const float* values,
                                    const float* gate, float* out, int64_t n, int64_t pos0,
                                    int64_t heads, int64_t kv_heads, int64_t hd, int64_t window,
                                    int64_t block, int64_t threads) {
  attention_split(q, keys, values, gate, out, n, pos0, heads, kv_heads, hd, window, block,
                  threads, 0);
}

// ------------------------------------------------- Full attention
//
// The vision encoder's attention: every one of n tokens attends to all n,
// with no mask and no output gate.
//   q, out          [n, heads * hd]
//   keys, values    [n, kv_heads * hd]
// Query head h reads KV head h / (heads / kv_heads). Each (token, head) uses
// the scores against every key, scaled by `scale`,
// a float32 softmax, then the values weighted by the exponentials and the
// row divided by their sum once at the end. hd must be a multiple of 4.

static float full_attention_weights(float* scores, int64_t n, float max) {
  float sum = 0.0f;
  for (int64_t s = 0; s < n; s++) {
    const float e = expf(scores[s] - max);
    scores[s] = e;
    sum += e;
  }
  return 1.0f / sum;
}

static void attend_full_one(const float* q, const float* keys, const float* values, float* out,
                            float* scores, int64_t t, int64_t h, int64_t n, int64_t heads,
                            int64_t kv_heads, int64_t hd, float scale) {
  const int64_t q_dim = heads * hd, kv_dim = kv_heads * hd;
  const int64_t kvo = (h / (heads / kv_heads)) * hd;
  const float* qv = q + t * q_dim + h * hd;
  float max = -INFINITY;
  for (int64_t s = 0; s < n; s++) {
    const float v = dot_hd(qv, keys + s * kv_dim + kvo, hd) * scale;
    scores[s] = v;
    if (v > max) max = v;
  }
  const float inv = full_attention_weights(scores, n, max);
  const float* v0 = values + kvo;
  float* o = out + t * q_dim + h * hd;
  int64_t d = 0;
#ifdef LAB_NEON
  // Sixteen dimensions per pass over the keys keep four accumulators.
  for (; d + 16 <= hd; d += 16) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    for (int64_t s = 0; s < n; s++) {
      const float* row = v0 + s * kv_dim + d;
      const float p = scores[s];
      a0 = vfmaq_n_f32(a0, vld1q_f32(row), p);
      a1 = vfmaq_n_f32(a1, vld1q_f32(row + 4), p);
      a2 = vfmaq_n_f32(a2, vld1q_f32(row + 8), p);
      a3 = vfmaq_n_f32(a3, vld1q_f32(row + 12), p);
    }
    vst1q_f32(o + d, vmulq_n_f32(a0, inv));
    vst1q_f32(o + d + 4, vmulq_n_f32(a1, inv));
    vst1q_f32(o + d + 8, vmulq_n_f32(a2, inv));
    vst1q_f32(o + d + 12, vmulq_n_f32(a3, inv));
  }
  for (; d < hd; d += 4) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int64_t s = 0; s < n; s++) acc = vfmaq_n_f32(acc, vld1q_f32(v0 + s * kv_dim + d), scores[s]);
    vst1q_f32(o + d, vmulq_n_f32(acc, inv));
  }
#else
  for (; d + 16 <= hd; d += 16) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (int64_t s = 0; s < n; s++) {
      const float* row = v0 + s * kv_dim + d;
      const __m256 p = _mm256_set1_ps(scores[s]);
      a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row), p, a0);
      a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + 8), p, a1);
    }
    _mm256_storeu_ps(o + d, _mm256_mul_ps(a0, _mm256_set1_ps(inv)));
    _mm256_storeu_ps(o + d + 8, _mm256_mul_ps(a1, _mm256_set1_ps(inv)));
  }
  for (; d < hd; d += 4) {
    __m128 acc = _mm_setzero_ps();
    for (int64_t s = 0; s < n; s++) {
      acc = _mm_fmadd_ps(_mm_loadu_ps(v0 + s * kv_dim + d), _mm_set1_ps(scores[s]), acc);
    }
    _mm_storeu_ps(o + d, _mm_mul_ps(acc, _mm_set1_ps(inv)));
  }
#endif
}

#ifdef LAB_NEON
// Four consecutive queries of one head share each K and V load. Keep the
// two dot_hd accumulators and the key order of attend_full_one for each row.
static void attend_full_four(const float* q, const float* keys, const float* values,
                             float* out, float* scores, int64_t n, int64_t q_dim,
                             int64_t kv_dim, int64_t hd, float scale) {
  float max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  for (int64_t s = 0; s < n; s++) {
    const float* k = keys + s * kv_dim;
    float32x4_t lo[4] = {0}, hi[4] = {0};
    for (int64_t d = 0; d < hd; d += 8) {
      const float32x4_t k0 = vld1q_f32(k + d), k1 = vld1q_f32(k + d + 4);
      for (int i = 0; i < 4; i++) {
        const float* row = q + i * q_dim + d;
        lo[i] = vfmaq_f32(lo[i], vld1q_f32(row), k0);
        hi[i] = vfmaq_f32(hi[i], vld1q_f32(row + 4), k1);
      }
    }
    for (int i = 0; i < 4; i++) {
      const float v = lane_sum(vaddq_f32(lo[i], hi[i])) * scale;
      scores[i * n + s] = v;
      if (v > max[i]) max[i] = v;
    }
  }
  float inv[4];
  for (int i = 0; i < 4; i++) {
    inv[i] = full_attention_weights(scores + i * n, n, max[i]);
  }
  for (int64_t d = 0; d < hd; d += 16) {
    float32x4_t acc[4][4] = {0};
    for (int64_t s = 0; s < n; s++) {
      const float* row = values + s * kv_dim + d;
      for (int j = 0; j < 4; j++) {
        const float32x4_t v = vld1q_f32(row + 4 * j);
        for (int i = 0; i < 4; i++) {
          acc[i][j] = vfmaq_n_f32(acc[i][j], v, scores[i * n + s]);
        }
      }
    }
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        vst1q_f32(out + i * q_dim + d + 4 * j, vmulq_n_f32(acc[i][j], inv[i]));
      }
    }
  }
}
#endif

typedef struct {
  const float *q, *keys, *values;
  float* out;
  int64_t tasks, n, heads, kv_heads, hd, batch;
  float scale;
} FullAttention;

static void full_attention_chunk(const void* job, int64_t c, int64_t chunks) {
  const FullAttention* a = (const FullAttention*)job;
  float* scores = (float*)malloc((size_t)a->n * a->batch * sizeof(float));
  for (int64_t k = a->tasks * c / chunks; k < a->tasks * (c + 1) / chunks; k++) {
#ifdef LAB_NEON
    if (a->batch == 4) {
      // Visit all query blocks for one head before moving to the next.
      const int64_t blocks = a->n / 4;
      const int64_t h = k / blocks, t = (k % blocks) * 4;
      const int64_t qo = (t * a->heads + h) * a->hd;
      const int64_t kvo = h / (a->heads / a->kv_heads) * a->hd;
      attend_full_four(a->q + qo, a->keys + kvo, a->values + kvo, a->out + qo, scores,
                       a->n, a->heads * a->hd, a->kv_heads * a->hd, a->hd, a->scale);
      continue;
    }
#endif
    attend_full_one(a->q, a->keys, a->values, a->out, scores, k / a->heads, k % a->heads, a->n,
                    a->heads, a->kv_heads, a->hd, a->scale);
  }
  free(scores);
}

LAB_EXPORT void lab_attention_full(const float* q, const float* keys, const float* values,
                                   float* out, int64_t n, int64_t heads, int64_t kv_heads,
                                   int64_t hd, double scale, int64_t threads) {
  int64_t batch = 1;
#ifdef LAB_NEON
  if (n % 4 == 0 && hd % 16 == 0) batch = 4;
#endif
  const int64_t tasks = (n / batch) * heads;
  const int64_t workers = threads < 1 ? 1 : (threads > tasks ? tasks : threads);
  const FullAttention a = {q, keys, values, out, tasks, n, heads, kv_heads, hd, batch, (float)scale};
  const int64_t runs = workers * CHUNKS_PER_THREAD < tasks ? workers * CHUNKS_PER_THREAD : tasks;
#ifdef _WIN32
  parallel_chunks(workers, runs, full_attention_chunk, &a);
#elif defined(__APPLE__)
  dispatch_apply((size_t)runs, DISPATCH_APPLY_AUTO, ^(size_t r) {
    full_attention_chunk(&a, (int64_t)r, runs);
  });
#else
#pragma omp parallel for num_threads((int)workers) schedule(dynamic, 1)
  for (int64_t r = 0; r < runs; r++) full_attention_chunk(&a, r, runs);
#endif
}

// The process's physical footprint in bytes, the figure iOS compares with
// an app's memory limit; on Windows, the working set; -1 where unavailable.
LAB_EXPORT int64_t lab_phys_footprint(void) {
#ifdef __APPLE__
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) {
    return -1;
  }
  return (int64_t)info.phys_footprint;
#elif defined(_WIN32)
  PROCESS_MEMORY_COUNTERS counters;
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters)) return -1;
  return (int64_t)counters.WorkingSetSize;
#else
  return -1;
#endif
}

// ---------------------------------------------------------------- Q4
//
// llama.cpp's Q4_0, the format of Liquid's quantization-aware distilled
// LFM3 checkpoint, with nibbles and scales in separate arrays so NEON and
// the GPU load whole aligned blocks. Per row, blocks of 32 weights share an
// IEEE half scale d and store q in 0..15, two per byte: weight k of a block
// in the low nibble of byte k, weight k + 16 in the high nibble (GGUF's
// order). The weight is d * (q - 8): 4.5 bits per weight.

enum { Q4_BLOCK = 32 };

#ifdef LAB_NEON
static inline float half_to_float(uint16_t bits) {
  _Float16 h;
  memcpy(&h, &bits, sizeof h);
  return (float)h;
}

static inline uint16_t float_to_half(float f) {
  const _Float16 h = (_Float16)f;
  uint16_t bits;
  memcpy(&bits, &h, sizeof bits);
  return bits;
}
#else
// F16C, rounding to nearest even as the conversion to _Float16 does.
static inline float half_to_float(uint16_t bits) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

static inline uint16_t float_to_half(float f) {
  return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
}
#endif

// llama.cpp's quantize_row_q4_0_ref: the weight of largest magnitude maps
// to q = 0, so d = that weight / -8.
LAB_EXPORT void lab_quantize_q4(const float* w, uint8_t* qs, uint16_t* scales, int64_t rows,
                                int64_t cols) {
  const int64_t blocks = cols / Q4_BLOCK;
  for (int64_t r = 0; r < rows; r++) {
    for (int64_t b = 0; b < blocks; b++) {
      const float* src = w + r * cols + b * Q4_BLOCK;
      float amax = 0.0f, max = 0.0f;
      for (int k = 0; k < Q4_BLOCK; k++) {
        const float a = src[k] < 0 ? -src[k] : src[k];
        if (a > amax) {
          amax = a;
          max = src[k];
        }
      }
      const float d = max / -8.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      scales[r * blocks + b] = float_to_half(d);
      uint8_t* q = qs + (r * cols + b * Q4_BLOCK) / 2;
      for (int k = 0; k < Q4_BLOCK / 2; k++) {
        const int8_t lo = (int8_t)(src[k] * id + 8.5f);
        const int8_t hi = (int8_t)(src[k + 16] * id + 8.5f);
        q[k] = (uint8_t)((lo > 15 ? 15 : lo) | ((hi > 15 ? 15 : hi) << 4));
      }
    }
  }
}

#ifdef LAB_NEON
// Weights Q4, input float: widen each nibble to float and multiply.
static float dot_q4_f32(const uint8_t* row, const uint16_t* row_scales, const float* x,
                        int64_t blocks) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t eight = vdupq_n_s8(8);
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < blocks; b++) {
    const uint8x16_t v = vld1q_u8(row + b * 16);
    const int8x16_t halves[2] = {
        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, mask)), eight),
        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight),
    };
    float32x4_t s = vdupq_n_f32(0.0f);
    for (int h = 0; h < 2; h++) {
      const int16x8_t lo = vmovl_s8(vget_low_s8(halves[h]));
      const int16x8_t hi = vmovl_high_s8(halves[h]);
      const float* xb = x + b * Q4_BLOCK + 16 * h;
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(xb));
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(lo)), vld1q_f32(xb + 4));
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(xb + 8));
      s = vfmaq_f32(s, vcvtq_f32_s32(vmovl_high_s16(hi)), vld1q_f32(xb + 12));
    }
    acc = vfmaq_n_f32(acc, s, half_to_float(row_scales[b]));
  }
  return lane_sum(acc);
}

// Weights Q4, input int8 (quantized per block as for Q8): the nibbles
// become int8 in -8..7 and go through sdot, as llama.cpp's q4_0 x q8_0 dot.
static float dot_q4_sdot(const uint8_t* row, const uint16_t* row_scales, const int8_t* xq,
                         const float* xs, int64_t blocks) {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t eight = vdupq_n_s8(8);
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int64_t b = 0; b < blocks; b++) {
    const uint8x16_t v = vld1q_u8(row + b * 16);
    const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, mask)), eight);
    const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), eight);
    int32x4_t d = vdupq_n_s32(0);
    d = vdotq_s32(d, lo, vld1q_s8(xq + b * Q4_BLOCK));
    d = vdotq_s32(d, hi, vld1q_s8(xq + b * Q4_BLOCK + 16));
    acc = vfmaq_n_f32(acc, vcvtq_f32_s32(d), half_to_float(row_scales[b]) * xs[b]);
  }
  return lane_sum(acc);
}
#else
// A block's 16 bytes of nibbles as its 32 weights in -8..7, in order.
static inline __m256i q4_block(const uint8_t* bytes) {
  const __m128i v = _mm_loadu_si128((const __m128i*)bytes);
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask),
                                     _mm_and_si128(v, mask));
  return _mm256_sub_epi8(q, _mm256_set1_epi8(8));
}

static float dot_q4_f32(const uint8_t* row, const uint16_t* row_scales, const float* x,
                        int64_t blocks) {
  __m128 acc = _mm_setzero_ps();
  for (int64_t b = 0; b < blocks; b++) {
    const __m256i q = q4_block(row + b * 16);
    __m128 s = fma16_i8(_mm_setzero_ps(), _mm256_castsi256_si128(q), x + b * Q4_BLOCK);
    s = fma16_i8(s, _mm256_extracti128_si256(q, 1), x + b * Q4_BLOCK + 16);
    acc = _mm_fmadd_ps(s, _mm_set1_ps(half_to_float(row_scales[b])), acc);
  }
  return lane_sum(acc);
}

static float dot_q4_sdot(const uint8_t* row, const uint16_t* row_scales, const int8_t* xq,
                         const float* xs, int64_t blocks) {
  __m128 acc = _mm_setzero_ps();
  for (int64_t b = 0; b < blocks; b++) {
    const __m128i d =
        sdot_block(q4_block(row + b * 16), _mm256_loadu_si256((const __m256i*)(xq + b * Q4_BLOCK)));
    acc = _mm_fmadd_ps(_mm_cvtepi32_ps(d), _mm_set1_ps(half_to_float(row_scales[b]) * xs[b]), acc);
  }
  return lane_sum(acc);
}
#endif

static void q4_rows(const Product* p, int64_t r0, int64_t r1) {
  const int64_t rows = p->rows, cols = p->cols, blocks = cols / Q4_BLOCK;
  for (int64_t r = r0; r < r1; r++) {
    const uint8_t* row = (const uint8_t*)p->qs + r * cols / 2;
    const uint16_t* row_scales = (const uint16_t*)p->scales + r * blocks;
    for (int64_t t = 0; t < p->n; t++) {
      p->ys[t * rows + r] =
          p->mode == 1
              ? dot_q4_sdot(row, row_scales, p->xq + t * cols, p->xsc + t * blocks, blocks)
              : dot_q4_f32(row, row_scales, p->xs + t * cols, blocks);
    }
  }
}

#ifdef _WIN32
static void q4_chunk(const void* job, int64_t c, int64_t chunks) {
  const Product* p = (const Product*)job;
  q4_rows(p, boundary(p->rows, c, chunks), boundary(p->rows, c + 1, chunks));
}
#endif

// lab_gemm_q8 for Q4 weights; the same modes, scratch and thread split.
LAB_EXPORT void lab_gemm_q4(const uint8_t* qs, const uint16_t* scales, const float* xs,
                            int8_t* xq, float* xsc, float* ys, int64_t rows, int64_t cols,
                            int64_t n, int64_t threads, int64_t mode) {
  if (mode == 1) lab_quantize_q8(xs, xq, xsc, n, cols);
  const Product p = {qs, scales, xs, xq, xsc, ys, rows, cols, n, mode};
  const int64_t workers = threads < 1 ? 1 : threads;
#ifdef __APPLE__
  dispatch_apply((size_t)workers, DISPATCH_APPLY_AUTO, ^(size_t w) {
    q4_rows(&p, boundary(rows, (int64_t)w, workers), boundary(rows, (int64_t)w + 1, workers));
  });
#else
  const int64_t chunks = workers == 1 ? 1 : workers * CHUNKS_PER_THREAD;
#ifdef _WIN32
  parallel_chunks(workers, chunks, q4_chunk, &p);
#else
#pragma omp parallel for num_threads((int)workers) schedule(dynamic, 1)
  for (int64_t c = 0; c < chunks; c++) {
    q4_rows(&p, boundary(rows, c, chunks), boundary(rows, c + 1, chunks));
  }
#endif
#endif
}
