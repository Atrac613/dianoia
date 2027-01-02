## 0.11.0

- Add **Gemma 3** dense text model family support (`ModelArchitecture.gemma3`,
  `model_type: "gemma3_text"` / `"gemma3"`, GGUF `general.architecture:
  "gemma3"`): 5:1 hybrid sliding-window / full attention with separate local
  (`10,000`) and global (`1,000,000`) RoPE bases, QK-norm, sandwich norms,
  `sqrt(hidden_size)` embedding scaling (`TextModelConfig.embeddingScale`),
  PyTorch-compatible `gelu_pytorch_tanh` **GeGLU** kernels on CPU, Metal and
  Vulkan (`geglu.comp` / `lab_gpu_enc_geglu`), `Gemma3ChatFormat`
  (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`),
  `gemma3TensorName`, and standalone single-file GGUF import (`_importGemma3`).
- Add **SentencePiece BPE** tokenizer support (`tokenizer.ggml.model: "llama"`,
  score-driven `O(L log L)` merges via binary heap + doubly-linked list,
  `▁` space mapping, `add_space_prefix`, `<0x00>`..`<0xFF>` UTF-8 byte
  fallback, and prefix-trie added-token matching in `BpeTokenizer`), plus
  `GgufFile.floatArray` and SentencePiece `ggufTokenizerJson` synthesis.
  Verified end-to-end on real standalone `google_gemma-3-1b-it-Q4_K_M.gguf`
  (zero HF side files): imports in 4.0 s, loads in 0.3 s, Metal GPU ~146–153
  tok/s decode on English, Japanese and 128-token generation, matching CPU.
- Run `Lfm3AudioEncoder`'s 3-stage Conv2d downsampling stem and
  `pre_encode.out` projection on Metal and Vulkan GPU (`audio_conv2d` and
  `audio_bias_silu` kernels reusing tiled `gemm_f32` for 1x1 pointwise
  convolutions), fusing downsampling + all 17 encoder layers + `post_ln` into
  **one GPU command buffer** (`GpuLinear.tryAudioEncode` / `startAudioEncode` /
  `tryAudioDownsample`) with temporary scratch release for large clips, and add
  a threaded C `lab_audio_pointwise` fallback for Android and Windows CPUs. On
  an M2 Max with `LFM3-Omni-2B-Q4`, 30 s audio encoding drops from 84.6 ms to
  **39.5 ms** (2.14x faster vs 0.8.0, 9.6x vs 0.7.x, 759x real-time, relative
  L2 `2.71e-6` vs CPU) and 5 s clips drop from 19.1 ms to **9.4 ms** (2.03x).

## 0.10.0

- Promote on-device audio inference (single-clip ASR, streaming English
  LiveASR, text-to-speech synthesis and multi-turn interleaved voice
  conversation) to the public app API (`package:dianoia/dianoia.dart`) via
  `LocalAudioModel`, alongside `AudioTranscriptionResult`,
  `LiveTranscriptionSession`, `LiveTranscriptionUpdate`,
  `VoiceConversationSession`, `AudioConversationReply` and the unified
  cancellation exception `AudioRequestCancelled` (implemented by
  `AudioSynthesisCancelled` for backward compatibility).
- `LocalAudioModel.load` opens an installed `AudioGgufSpec` or `OmniGgufSpec`
  bundle once, validates hidden-size compatibility upfront, accelerates the
  language backbone, 17-layer audio encoder (`encoderOnGpu`) and speech
  Depthformer (`generatorOnGpu`) on the GPU when available, serializes access
  to the shared language model across operations and cleans up safely on
  `cancel()` and `close()`.
- Verified end-to-end on real `LFM3-Audio-2B-Q4` and `LFM3-Omni-2B-Q4` bundles
  on Metal GPU across English ASR, Japanese ASR, streaming LiveASR, TTS and
  2-turn voice conversations with KV prefix reuse and zero leaked GPU buffers.

## 0.9.0

- Support **standalone single-file GGUF imports** without a Hugging Face model
  directory (`importGguf(ggufPath, null, outDir)` and
  `dianoia import-gguf --gguf=FILE --out=DIR` with `--model` optional):
  `GgufFile` lazily decodes string and integer metadata arrays
  (`stringArray` / `intArray`), `ggufConfigJson` and `ggufTokenizerJson`
  synthesize `config.json` and byte-level BPE `tokenizer.json` directly from
  embedded GGUF metadata (including Llama 3.1 / 3.2 `rope_freqs.weight` via
  `RopeSpec.freqFactors`), and LFM3 GGUFs without `partial_rotary_factor`
  fail loudly instead of guessing.
- Add **Qwen2 / Qwen2.5** dense model family support (`model_type: "qwen2"`
  and GGUF `general.architecture: "qwen2"`), including Q/K/V projection biases
  (`TextModelConfig.attentionBias`) on CPU (`LayerShard`, including
  multi-worker sharding) and Metal / Vulkan GPU (reusing existing
  `lab_gpu_enc_steer` mode 0 with zero new shaders), `Qwen2ChatFormat`
  (ChatML with `<tools>` / `<tool_call>` / `<tool_response>` and no `<think>`
  block), `qwen2TensorName`, and **Q5_0** GGUF decoding (`GgufType.q5_0` /
  `dequantizeQ5_0`, preserved as Q8 in auto-detected Q4 bundles).
- Verified end-to-end on real standalone Hugging Face GGUFs on an M2 Max
  (zero HF side files): `Qwen2.5-0.5B-Instruct-Q4_K_M` (133 Q5_0 + Q8_0 +
  Q6_K + Q4_K tensors, untied LM head and 72 QKV biases; imports in 1.8 s,
  Metal GPU ~206-226 tok/s decode for English, Japanese and tool calling) and
  `Llama-3.2-1B-Instruct-Q4_K_M` (`rope_freqs.weight`, Q/K un-permutation,
  Q4_K + Q6_K; imports in 4.0 s, Metal GPU ~200-214 tok/s decode for chat,
  arithmetic and tool calling), alongside `Qwen3-0.6B-Q8_0` (imports in 2.0 s).

## 0.8.0

- Add **Llama 3 / 3.1 / 3.2** dense model family support (`model_type: "llama"`
  and GGUF `general.architecture: "llama"`), including optional QK-norm bypass
  in CPU, Metal and Vulkan `head_norm_rope` kernels (`src/vulkan/spirv/`
  recompiled), Llama 3.1/3.2 smooth RoPE frequency scaling
  (`rope_type: "llama3"`), `Llama3ChatFormat` (`<|begin_of_text|>`,
  `<|start_header_id|>`, `ipython` tool responses and JSON tool-call parsing),
  `importHfCheckpoint` (`llamaTensorName`) and `importGguf` with lossless /
  streaming Q and K row un-permutation from llama.cpp's interleaved layout.
- Support **untied LM heads** (`tie_word_embeddings: false`, `lm_head.weight`,
  GGUF `output.weight`) across `TextModelConfig`, `importHfCheckpoint`,
  `importGguf`, `LayerShard` (including multi-worker sharding) and `GpuForward`
  (skipping GPU buffer wrapping for CPU-only `model.embed_tokens.weight` when
  untied).
- Generalize `importGguf` (and `dianoia import-gguf` with optional
  `--weights=q4|q8`) to decode **Q4_K**, **Q5_K**, **Q6_K**, **Q4_0**,
  **Q8_0**, **F16**, **BF16** and **F32** tensors (`Q4_K_M`, `Q5_K_M`, etc.)
  via row-chunked `GgufFile.bytesRange` and `NativeQ4Matrix.quantizeRows`,
  auto-detecting Q4 vs Q8 bundles while preserving higher-precision
  `Q6_K`/`Q5_K`/`Q8_0` body tensors as Q8 in auto-detected Q4 bundles and
  keeping token embeddings and untied LM heads as Q8.
- Run `Lfm3AudioEncoder`'s 17-layer backbone (10 causal conv + 7 causal
  sliding-window attention layers + `post_ln`) on the GPU in one command buffer
  (`GpuLinear.tryAudioLayers` / `startAudioLayers`, reusing existing Metal and
  Vulkan kernels with zero new shaders), parallelize and unroll C audio
  downsampling (`lab_audio_depthwise` / `lab_audio_pointwise`) and add unary
  in-place `nativeSiluInPlace`. On an M2 Max with LFM3-Omni-2B Q4, 30 s audio
  encoding drops from 379.1 ms to 84.6 ms (4.48 times as fast; downsample from
  264.5 ms to 53.5 ms, 17-layer backbone from 108.0 ms to ~25 ms; 5 s clip
  from 193.7 ms on CPU to 19.1 ms on GPU, relative L2 3.08e-6 vs CPU).

## 0.7.5

- Fix a non-uniform `threadgroup_barrier` in Metal's float32 tiled GEMM
  (`gemm_f32_tiles` in `src/metal/lab_metal.m`) where edge tiles could
  diverge across SIMD groups within a threadgroup.
- Check `Lfm3VisionEncoder` closed state before validating pixels or
  allocating geometry in `encode` and `encodeAsync`.
- Include `hiddenSize` alongside `intermediateSize` in Vulkan's workgroup
  limit check for GPU-resident vision layers (`GpuLinear`).

## 0.7.4

- Metal causal prefill attention on Apple7+ GPUs now shares the SIMD-group
  matrix FlashAttention kernel (`attention_tiles<T, HD>`, 32 queries by 32
  keys, toggled with `setMatrixChunks`) with vision full attention, covering
  both `f32` and `f16` KV caches (`head_dim` 128 when `n >= 16`), sliding
  windows and optional per-head output gates. On an M2 Max, Qwen3-0.6B Q8
  (`f16` KV) prefill drops from 5,448 ms to 2,799 ms at 4,096 tokens
  (1.95 times as fast) and from 21,654 ms to 8,809 ms at 8,192 tokens
  (2.46 times); Qwen3-1.7B Q8 drops from 6,326 ms to 4,487 ms at 4,096
  tokens (1.41 times) and from 23,110 ms to 12,648 ms at 8,192 tokens
  (1.83 times), matching the reference within a relative L2 of 9.4e-4
  (1.5e-6 on LFM3 `f32` gated sliding-window attention).
- Speech generation's Depthformer (`Lfm3AudioGenerator.useGpu()`, enabled
  automatically by `AudioSynthesizer.load` when the language model runs on
  the GPU and by the `--gpu` audio/omni CLI tools) now runs each MaskGIT
  pass in one GPU command buffer (`GpuDepthformer`, packing its Q4 weights
  into one ~47 MB buffer and fusing Pass 0's `proj_in`, bias and mask
  embedding, on Metal and Vulkan via gated `lab_gpu_enc_attention_full`).
  LiquidCodec and `feedback` stay on the CPU so codec decoding keeps
  overlapping with `TextModel.forward` via `meanwhile`. On an M2 Max with
  LFM3-Audio-2B Q4, `sampleFrame` drops from 34.97 ms (CPU float32) and
  18.67 ms (CPU int8) to 5.65 ms (6.19 times vs float32, 3.31 times vs int8,
  relative L2 1.71e-6 vs CPU float32 with 12/12 top-1 agreement), and
  end-to-end TTS runs at 12.43 ms a frame (6.44 times real time; 6.59 times
  on LFM3-Omni-2B Q4).
- Vision encoding on GPU now runs 2D gated depthwise spatial convolution
  (`vision_conv` / `lab_gpu_enc_vision_conv`, Metal and Vulkan), float32
  patch projection (`lab_gpu_enc_matmul_f32`, SIMD-group tiled on Apple7+
  Metal and Vulkan `gemm_f32.comp`) and `embedding_norm` on the GPU,
  keeping the residual stream, RoPE table and raster-to-token indices
  resident on the GPU across all layers (`GpuLinear.tryVisionLayers` runs
  patchifier, embedding norm and all 14 layers in one command buffer for
  `encode`; `GpuLinear.startVisionLayers` / `GpuVisionRunner` runs one
  command buffer per stage for `encodeAsync` and `capture`). On an M2 Max
  with LFM3-Omni-2B Q4, 256-token image encoding drops from 136 ms to
  77.4 ms (`encodeAsync` 80.9 ms, 1.76 times as fast) and 1,024-token
  encoding drops from 535 ms to 358.6 ms (`encodeAsync` 410.3 ms, 1.49 times
  vs 0.7.3 and 3.86 times vs 0.7.2, relative L2 7.3e-6 vs CPU).

## 0.7.3

- Audio log-mel feature extraction (`Lfm3AudioFrontend`) now uses a
  400-point real-input mixed-radix FFT (200-point complex FFT factored as
  8 x 5 x 5) and sparse Slaney mel filter bank instead of a direct DFT,
  running frames in parallel in C (`lab_audio_log_mel`) when native kernels
  are loaded and falling back to the same FFT in Dart. On an M2 Max, 30 s
  of audio (2,999 frames) drops from 1,564 ms to 3.01 ms in C (520 times as
  fast) and 28 ms in Dart (56 times); a 1 s LiveASR chunk drops from 55 ms
  to 0.11 ms in C and 0.53 ms in Dart, with zero max difference between the
  two paths.
- Vision full attention on Apple7+ Metal GPUs now tiles 32 queries by 32
  keys using `simdgroup_float8x8` matrices (`attention_full_tiles` for
  `head_dim` 64 and 128 when `n >= 32`, toggled with `setMatrixChunks`).
  On an M2 Max with LFM3-VL-2B, 1,024-token image encoding (3,888 patches)
  drops from 1,384 ms to 586 ms (2.36 times as fast; attention+FFN layers
  from 1,025 ms to 241 ms, 4.25 times), and 256-token encoding drops from
  190 ms to 146 ms (attention+FFN from 80 ms to 43 ms), within a relative
  L2 of 2.7e-5 of the reference kernel.
- Speech generation (`Lfm3AudioGenerator`, used by `AudioSynthesizer`)
  computes `a.gen.code.proj_in` once per frame across the three MaskGIT
  passes, uses native C kernels for RMSNorm, residual addition, SwiGLU and
  attention (`nativeFullAttention` for the Depthformer and sliding-window
  gated `nativeAttention` for LiquidCodec), adds block-level Q4/Q8
  `NativeMatrix.addRow` with table-backed `halfToDouble`, and reuses RoPE,
  sampler and inverse FFT buffers. On an M2 Max with LFM3-Omni-2B Q4
  (`int8Inputs: true`), `sampleFrame` drops from 24.3 ms to 18.8 ms a frame
  (1.30 times as fast), single-frame LiquidCodec from 6.46 ms to 4.88 ms
  (1.32 times) and `feedback` from 0.62 ms to 0.037 ms (16.6 times).
- `validateAudioBundle` and `validateOmniBundle` verify the largest payload
  (`language/lfm3-q4.cache`, with per-MiB cancellation checks) on the
  caller isolate while hashing `mmproj` and metadata in parallel on a
  worker isolate. On an M2 Max, verifying the 1.4 GB LFM3-Omni Q4 bundle
  drops from 914 ms to 801 ms (1.14 times as fast).

## 0.7.2

- Vision bundles load faster and wait until the first image to build the
  encoder. `LocalVisionModel.loadBundle` verifies language and vision
  weights in parallel worker isolates while parsing the tokenizer once when
  both copies match, and text-only turns skip encoder setup altogether.
- Verified vision bundles cache their quantized Q8 encoder matrices in
  `vision-q8.cache` (with 64-byte aligned values and scales and a SHA-256
  digest covering the data, layout and verified manifest hashes) and wrap
  the entire mapping as one GPU buffer (`GpuLinear.wrapMapped`). On an M2
  Max with LFM3-VL-2B, GPU encoder setup drops from 236 ms to 5.6 ms (110
  buffers to 27) and adds 0.1 MiB of physical memory instead of 204 MiB on
  Metal; Vulkan evicts the mapped CPU pages after copying.
- Vision attention and feed-forward blocks now run on the GPU in one
  command buffer each (`GpuLinear.tryVisionAttention`,
  `GpuLinear.tryVisionFfn`, on Metal and Vulkan): Q/K/V projections, head
  RMSNorm, axial RoPE, bidirectional full attention (tiling past
  threadgroup or shared memory limits) and output projection for attention;
  RMSNorm, gate and up projections, SwiGLU and down projection for FFN.
  Convolution projections and fallback paths also batch GPU projections and
  read shared outputs directly. On an M2 Max with LFM3-VL-2B, GPU FFN
  blocks run 4.1 times as fast at 256 tokens (5.2 ms vs 21.3 ms a layer)
  and 3.3 times as fast at 1,024 tokens (16.2 ms vs 53.5 ms), and attention
  layers match convolution layer time (down from 6.5 times). Vulkan shaders
  are compiled and checked in, not yet run on a Vulkan device.
- Native C kernels now run the vision pipeline's fixed-point bicubic RGB
  resize (`lab_vision_resize_rgb`, bit-exact with Dart and PyTorch), patch
  projection, RMSNorm, spatial convolution, axial RoPE rotation, residual
  addition, projector LayerNorm and erf-based GELU, and SiLU (vectorized
  with Accelerate's double-precision exponential on Apple platforms). On an
  M2 Max, `prepareRgb` drops from 110 ms to 14 ms for 640x480 to 256 tokens
  and from 397 ms to 14 ms for 4032x3024 to 256 tokens (28 times as fast).
  On the CPU backend and fallback, attention layers share one axial RoPE
  table per image and ARM64 full attention batches four queries per K/V
  load when shapes allow.
- `Lfm3AudioEncoder` reuses the native C RMSNorm, residual addition, SiLU
  and projector LayerNorm/GELU kernels, and on `--gpu` runs grouped Q/K/V
  projections, shared output views and fused GPU FFN blocks. On an M2 Max
  with LFM3-Omni-2B Q4, a 30 s clip (3,000 frames, 375 tokens) encodes in
  1.04 s on Metal vs 5.26 s on CPU (max absolute difference 1.1e-6,
  relative L2 1.7e-6).
- Lab: `package:dianoia/lab.dart` now exports `VisionCache` and
  `VisionCacheMapping` (`lib/src/vision_cache.dart`).

## 0.7.1

- Checking an installed model before it loads is about ten times as fast on
  an M2 Max: SHA-256 now runs in C with the arm64 CPU's own instructions
  (`src/c/lab_sha256.c`) instead of in Dart. The 1.4 GB of LFM3-Omni Q4 take
  1.0 s instead of 9.8 s. `validateOmniBundle`, `validateAudioBundle`,
  `validateVlBundle` and downloads use it and still read every byte. arm64
  CPUs without the instructions, and Windows, get plain C, twice as fast as
  Dart on the same Mac; platforms without native kernels keep
  package:crypto. The `check` callback of the bundle checks is called before
  each megabyte instead of each 64 KB.

## 0.7.0

- Metal reads prompts 3.5 to 3.7 times as fast on an M2 Max and 2.7 times
  on an iPhone 15 Pro Max. Chunks of three or more tokens are multiplied by
  SIMD-group matrices (`gemm_tiles` in `lab_metal.m`), on the A14, M1 and
  later. On an M2 Max, 512 tokens go through LFM3-1.7B Q4 at 1,269 tok/s
  (344 before) and through Qwen3-1.7B Q8 at 1,283 (368 before); with 781
  prompt tokens, LFM3's first token comes after 0.65 s instead of 2.3 s. A
  pass of 16 tokens costs four of one, down from nine. The iPhone reads 512
  tokens through Qwen3-0.6B Q8 at 622 tok/s (229 before); chunks of more
  than 64 tokens gain it 6% at most, so 64 stays the default.
- The new kernels add up in another order, so a token's logits differ in
  the last bits between a chunk and a pass of its own: on the lab's
  prompts the old and new kernels' logits are within a KL divergence of
  3e-9, and every greedy token is the same.
  `GpuForward.setMatrixChunks(false)` (`--reference-gemm` on the command
  line) selects the old kernels, which `tool/lab_parity.sh` holds to the
  lab byte for byte.
- Qwen3 holds 4,096 tokens by default (2,048 before; still 2,048 on
  Vulkan, and for LFM3): `contextLength` of `LocalModel.load` is now
  nullable, and null means the model family's default. A sampled reply
  with `enableThinking` runs to the end of the context unless
  `maxNewTokens` caps it (512 before); greedy thinking still stops at 512.
- Qwen3's KV cache is stored in half precision on the CPU and Metal, which
  halves it to 115 KB a token (470 MB at 4,096 tokens, what 2,048 took).
  3,000 tokens into a conversation, an iPhone 15 Pro Max's GPU decodes
  Qwen3-0.6B at 32.5 ms a token instead of 41.4. Half against float32
  moves the next-token distribution by a KL divergence of about 1e-6. A
  state saved with one format does not load into the other, so Qwen3
  states saved by 0.6.0 start over. LFM3 and Vulkan keep float32.
- Decoding slows less deep into a conversation: past 512 keys, attention is
  split by blocks of keys, on the CPU everywhere and on the GPU on macOS.
  At 4,000 tokens on an M2 Max's GPU, Qwen3-0.6B takes 7.8 ms a token (15.2
  before) and 1.7B 12.2 (19.5 before); at 3,000 on an iPhone 15 Pro Max's
  CPU, 0.6B takes 108 ms (187 before), and less again with the half cache.
  An iPhone's GPU gains nothing from the split and keeps whole attention.
- GPU attention no longer caps the context at about 8,160 tokens on Apple
  GPUs and 4,096 on Vulkan: past what threadgroup memory holds, it walks
  the keys in tiles. Not yet run on a Vulkan device.
- Lab: `chatbench` checks state reuse on kernels that do not depend on how
  tokens are split into passes. On macOS the check had failed since
  attention is split by blocks of keys.
- Lab: `PROMPT_COST=1 tool/device_bench/run_ios_qwen3.sh` times both sets of
  kernels on an iPhone by chunk size and compares their logits.
- For long reasoning on small models: `SamplingParams.presencePenalty`
  discourages tokens the reply has already sampled;
  `ChatSession.thinkingBudget` (also on `LocalModel.chat`) closes
  reasoning that runs long with `thinkingCutoff`; and a `RepetitionGuard`
  (exported) closes reasoning that loops, or ends an answer that does.
  `ChatTurn.thinkingCut` and `stoppedOnRepetition` report which happened.
  With thinking on and a budget, `chat` lets the reply run to the end of
  the context.
- `ChatSession.send` takes `checkLine`, which checks each line as it ends
  and has a rejected one rewound and sampled again, hotter, up to
  `lineRetries` times (`ChatTurn.rejectedLines`, `stoppedOnCheck`), and
  `insert`, which lets a tool such as a calculator write part of the
  reply (`ChatTurn.insertedTokens`).
- Lab: `tool/reasoning_canary.dart` measures how many steps of a long
  running sum a model gets right, live. With the inputs numbered and the
  sums written by a calculator, Qwen3-1.7B got all 200 steps right in
  every round. See `docs/long_reasoning.md`.
- `Calculator` (exported) evaluates the arithmetic expression that ends
  a line; `Calculator.complete` writes its result as a `send` `insert`.
- Lab: `tool/word_problem_canary.dart` grades answers and calculations
  on generated word problems, with or without thinking and a calculator,
  and can vote over several replies (`--votes`).
  With thinking and a 4,096-token budget, Qwen3-1.7B answered 55 of 60
  right with the calculator and 52 without; 0.6B about half.
  `--numbered=on` shows the problem one numbered sentence a line and asks
  for a line a sentence; `--shares=off` leaves out the sharing step. On
  12 to 32 steps, numbering took 1.7B from 25 to 38 of 60, and from 34 to
  55 without sharing steps. `--check=on` checks each numbered line
  against its sentence (`WordProblem.checkNumberedLine`) and
  `--attempts=N` solves a reply that stopped on a line again from the
  start: 57 of 60 with sharing steps, 59 without.
- `send(restarts:)` starts a reply over from the prompt, with a fresh
  seed, when a line fails `checkLine` on every retry
  (`ChatTurn.restarts`, `ChatTurn.discardedTokens`). The word problem
  canary's `--attempts` uses it.
- `send(checkLine:)` also checks the last line of a reply that ends
  without a newline, and rewinds it when rejected; before, a final
  `Answer:` line was never checked.
- A stop that `send`'s `onText` asks for on the token ending a line now
  comes after that line's check, and a rejected line takes the stop back;
  before, the line went unchecked.
- `RunningSumTask.segmentPrompt` asks for a segment of a running sum from
  a carried total. Lab: the reasoning canary's `--segment=N` works a
  round in fresh sessions of N steps each, carrying only the total, and
  `--restarts=N` starts a verified round over from the prompt. Whole,
  Qwen3-1.7B got none of four 1,000-step rounds right; in 200-step
  segments it got three, and one of two 2,000-step rounds. Shorter
  segments lose fewer rounds inside a segment and more at its end.

## 0.6.0

- Qwen3 dense models run for text, tool calling and thinking, alongside
  LFM3 (Qwen3-0.6B and Qwen3-1.7B checked). `ModelSpec.qwen3_0_6bQ8` and
  `ModelSpec.qwen3_1_7bQ8` install Qwen's official Q8_0 GGUFs; installing
  only rearranges their blocks, so nothing is quantized on the device.
  Qwen3 tool calls parse into the same `ToolCall`s as LFM3's; argument
  values that are not strings arrive as their JSON text. See
  `docs/qwen3_support.md`.
- `LocalModel.chat` and `ChatSession` take `sampling`, a `SamplingParams`
  (now exported by `package:dianoia/dianoia.dart`) with temperature, top-k,
  top-p, min-p and an optional seed. Greedy decoding stays the default;
  `SamplingParams.qwen3Thinking` and `qwen3NonThinking` are Qwen's
  recommendations. `enableThinking` (off by default) lets the model reason
  before it answers, and `ChatTurn.reply.reasoning` holds that reasoning.
- Replies stop on every end token the model declares, including those in
  `generation_config.json`, which `ModelSpec` installs and `pack` keeps in
  the bundle when it adds end tokens. LFM3 declares one, so its replies are
  unchanged.
- On Android, `InferenceBackend.auto` runs Qwen3 on the CPU kernels, which
  decode it faster than Vulkan and with less memory;
  `InferenceBackend.gpu` still uses Vulkan, which prefills long prompts
  about twice as fast.
- Conversations on models without conv layers (Qwen3) keep the whole
  common prefix of the cache when the prompt diverges, instead of
  re-feeding from the last checkpoint.
- On Vulkan, the Q8 cache's mapped pages are given back to the OS once the
  GPU has its copy, so the weights are no longer held twice: on a Pixel 8
  the Qwen3-1.7B GPU footprint drops from about 3.97 to 2.79 GB. GPU logits
  are copied out before Dart reads them.
- Quantized caches are named by architecture (`lfm3-q8.cache`,
  `qwen3-q8.cache`); `LocalModel.load` and the CLI find either.
- GGUF headers of files over 1 GiB parse on phones, and mapped views are
  capped at 1 GiB. Qwen3 GGUF metadata is checked against the config,
  `ModelSpec` file names are validated before installing, and a config with
  no end token is rejected with a clear error instead of a `TypeError`.
- CLI: `import-hf` imports Hugging Face Qwen3 checkpoints (BF16, one file
  or shards), `import-gguf` takes Qwen's Q8_0 GGUFs, and `ask` takes
  `--think`, `--temperature`, `--top-k`, `--top-p`, `--min-p` and `--seed`.
- Lab: `Lfm3Model`, `Lfm3Config` and `Lfm3Tokenizer` are now `TextModel`,
  `TextModelConfig` and `BpeTokenizer`; the old names remain as typedefs.
  Prompts render and replies parse through a per-family `ChatFormat`.
  `packTextBundle` and `buildTextBundle` move from the CLI into the
  library, and `lab.dart` also exports the sampler, the Hugging Face
  importer and the Qwen3 chat format.

## 0.5.0

- Text-to-speech is part of the app API. `package:dianoia/dianoia.dart`
  exports `AudioSynthesizer`, `renderAudioTtsPrompt`, `AudioSynthesisResult`,
  `AudioSynthesisCancelled`, `Lfm3SpeechVariant` and `encodeSpeechWav`.
  `AudioSynthesizer.load` opens an installed LFM3-Audio or LFM3-Omni bundle
  with the `LocalModel.load` options and int8 speech-generator inputs by
  default, and reports its `backend`; `close` cancels a running synthesis,
  waits for it to stop and frees what it loaded. The constructor over
  caller-owned parts is unchanged, and `close` leaves those parts open.
  `synthesize` throws `StateError` after `close`.
- Lab: `AudioSynthesizer` no longer exposes its `model`, `tokenizer` and
  `generator`, and `Lfm3SpeechVariant.of` is now `speechVariantOf`.

## 0.4.1

- `ChatSession.send` takes `suppressedTokens`, token IDs greedy decoding
  never picks in that reply. A caller that offers no tools can suppress
  `<tool_call>`: LFM3 otherwise often starts a call after tool results even
  when asked for a final answer. The end-of-sequence token is never
  suppressed, and an empty set decodes as before.
  `ChatSession.greedyToken` is the selection rule.

## 0.4.0

- The Flutter example's Omni preview supports English live transcription and
  live translation using the installed Omni model. In both speech previews,
  live translation queues a punctuated sentence after two seconds without
  new recognized text. It splits long sentences at word boundaries and
  continues after a sentence fails to translate.
- Omni photo questions, Omni image chat and voice conversations reuse the
  language state for matching turns, including their saved media embeddings.
- Native kernels accelerate audio attention and downsampling. Omni batch
  transcription and mixed-media tools can also run the encoder's quantized
  linear layers on the GPU. Live recording keeps those layers on the CPU.

- The speech sampler orders each codebook's candidates with a stable merge
  sort of integer keys instead of a comparator sort of boxed scores, with
  the same order and arithmetic, so the same codes: a frame's sampling takes
  24 ms instead of 28 on an M2 Max. On a cool iPhone 15 Pro Max int8 speech
  now generates at 1.00-1.03 times real time.
- `Lfm3Model.forward` takes `meanwhile`, CPU work run while the last
  chunk computes on the GPU (the GPU layer's new `lab_gpu_wait` lets a
  command buffer be committed now and waited for later). Speech synthesis
  and spoken replies decode each frame to audio that way while the frame is
  fed back, with the same audio as before; `decodeSpeechReply`'s `feed`
  gets the frame's decoding as `meanwhile`. On an iPhone 15 Pro Max int8
  speech takes 1.05-1.10 times real time instead of 1.14.
- Faster speech generation. `Lfm3AudioGenerator.load`'s `int8Inputs`
  quantizes the depth decoder's and codec's product inputs to int8 and uses
  the CPU's integer dot products, as the language model's CPU path does;
  the example app and the `--int8-inputs` flag of the audio and Omni tools
  use it. Speech then differs from the float reference (depth logits by
  about 1.4% relative L2); English and Japanese test sentences synthesized
  with it transcribe back to the same text. On an M2 Max speech generates
  at 0.6 times real time instead of 0.87; on an iPhone 15 Pro Max at 1.14
  times real time instead of 1.7-3.0 (the device bench's new `speech`
  mode). The depth decoder also applies
  only the output heads of the four codebooks each pass samples, which
  leaves every frame unchanged.
- Image conversations reuse language state between turns. `Lfm3Model`'s
  `prefill` and `forward` take `embeddingKeys` for embedding overrides, and
  `prefill` reuses an override position only where it was fed under an
  equal key; `VisionPrompt.prefill`'s `imageKeys` uses it, and
  `VisionChatSession` keys each image by its attachment. A follow-up then
  feeds only its new tokens, with the same logits as feeding everything
  again (`ChatTurn.reusedTokens` is no longer always zero). On an M2 Max a
  follow-up to a 640x480 image reaches its first token in 0.07 s instead of
  1.16 s on the GPU, and 0.32 s instead of 6.1 s on the CPU.
- `LocalVisionModel` quantizes the LFM3-VL vision encoder's linear weights
  (BF16 in the checkpoint) to Q8 at load (`Lfm3VisionEncoder.load`'s
  `quantize`) and runs their products on the GPU with a GPU language model,
  otherwise in the native CPU kernels, instead of in Dart over float32.
  This changes the encoder's outputs: on the official QAD Q4 bundle three
  cards (Japanese and Latin OCR, a shapes photo) give the same answers as
  before on the CPU and the GPU. On an M2 Max a 640x480 image (320 prompt
  tokens) reaches its first token in 3.2-3.4 s instead of 19.5 s on the
  GPU and 10.6 s instead of 23.7 s on the CPU, and peak memory drops from
  1.1 to 0.6 GB (GPU) and 2.2 to 1.5 GB (CPU). Closing a vision model now
  frees its encoder's native and GPU memory.
- `Lfm3VisionEncoder.useGpu` moves the products of an encoder's native Q4
  or Q8 matrices (an mmproj GGUF's, as LFM3-Omni loads them) to the GPU
  through the new `GpuLinear`, keeping a second copy of those matrices in
  GPU memory; the rest of the encoder stays on the CPU. Outputs differ
  from the CPU kernels' in the last bits (relative L2 2.5e-6). The Omni
  tool's `--gpu` and the example's Omni chat use it when the language model
  is on the GPU. On an M2 Max a 300-token image encodes in 2.0 s instead of
  5.8 s, and an image question takes 3.9 s instead of 7.6 s.
- The vision encoder's attention runs in C on every native thread
  (`lab_attention_full`, `nativeFullAttention`) when the native kernels
  are loaded with their attention on, instead of in Dart. Its sums run in
  another order, so encoder outputs differ from the Dart path's in the
  last bits (relative L2 5e-6 on LFM3-Omni-2B). On an M2 Max with 4 threads
  a 640x480 image (300 image tokens) encodes in 5.8 s instead of 9.0 s.
- Faster decoding on Metal with the same bits. A one-token matrix product
  now gives each SIMD group two rows instead of one (`gemv_q8_r2`,
  `gemv_q4_r2`; `GpuForward.decodeRows` selects 1, 2 or 4 and
  `restoreDecodeRowsDefault` the backend's default), and the attention
  kernel loads eight keys per step in both of its loops over the keys.
  Every output equals the old kernels' bit for bit (`tool/lab_parity.sh`).
  On an M2 Max under other load, old and new builds run alternately on a
  431-token prompt: Q4 decode 36-46 to 56-65 tok/s, Q8 31-33 to 37-47
  tok/s; prompt processing is unchanged. Not yet measured on an iPhone.
- `GpuForward.profiling` now works on Metal: each dispatch runs in a
  command buffer of its own, so `takeProfile` reports GPU time per kernel
  kind (the wall clock is far slower meanwhile). `dianoia run --gpu
  --kernel-profile` prints the breakdown for the prompt and for decoding.
- Experimental control vectors (activation steering) under
  `package:dianoia/lab.dart`: `ControlVector` adds a direction to, or
  projects it out of, the residual stream leaving chosen layers, and
  `Lfm3Model.setControlVector` applies one on the CPU path and on the GPU
  (a new `steer` kernel for Metal and Vulkan; Vulkan is so far checked on
  its own kernel only, not on a device). Vectors load from safetensors or
  llama.cpp GGUF control-vector files and save as safetensors.
  `tool/control_vector_extract.dart` builds one from two contrasting prompt
  sets, reports how well each layer separates them (a leave-one-out d',
  `LayerSeparation`) and leaves out layers below `--min-separation`;
  `tool/control_vector_probe.dart` compares replies with and without it.
  `benchmarkControlVector` and `tool/control_vector_bench.dart` check a
  vector on a device's CPU and GPU, and the device bench app runs them on
  an iPhone (`tool/device_bench/run_ios_control_vector.sh`).
  `LocalModel` and `LocalVisionModel` take a vector between replies
  through lab-only extensions (`setControlVector`, `controlVector`);
  `package:dianoia/dianoia.dart` is unchanged.
  `tool/control_vector_eval.dart` (`ControlVectorEval`) measures one
  configuration on refused, benign and reference-answer sets: refusal
  openings, first-token KL, reply agreement and reference likelihood,
  reporting counts and likelihoods only.
  The example's text chat has an experimental control vector menu, fed
  from a `control_vectors` folder in the app's documents.
  See docs/control_vectors.md.

## 0.3.0

- Experimental LFM3-Omni-2B Q4_0 under `package:dianoia/lab.dart`. One turn
  can mix text, images, audio clips and a video with its soundtrack
  (`prepareOmniPrompt`, `Lfm3VideoProcessor`), answered in text, speech or
  interleaved text and speech (`decodeSpeechReply`). The LFM3-Audio
  transcription, speech and conversation APIs also run Omni.
  `OmniGgufSpec.lfm3OmniQ4` installs the official pair with `ModelStore`;
  `tool/prepare_omni_q4.dart` and `tool/omni_q4_chat.dart` are the research
  tools. LiveASR stays LFM3-Audio only.
- The Flutter example adds an Omni preview with an **Ask about a photo** mode,
  by voice or text, with an optional spoken reply, and follow-up questions
  that keep the photo and earlier answers in context. Its photo picker, shared
  with the VL chat, also accepts HEIC and HEIF photos and converts them to
  upright PNG. Speech playback now creates a missing temporary directory.
  Its **Text chat** button opens the same bundle in the text chat, with
  images on any message.
- The audio preview adds **Live translation (English)**: each sentence LiveASR
  finishes is translated as text (Japanese, Chinese, Korean, French, Spanish
  or German) by a text-only copy of the bundle's language backbone, running
  on the CPU in its own isolate beside the GPU recognition.
- `Lfm3Tokenizer.addedTokenIn` finds control tokens spelled out in text that
  must stay plain.
- `Lfm3SpeechVariant` carries each checkpoint's prompt conventions, and
  `Lfm3SpeechSampling` reads the speech sampling defaults from the mmproj.
  The generator's `sampleFrame` uses those defaults when an option is
  omitted, including Omni's 64-frame repetition window.
- `loadVisionEncoderGguf` loads the vision tower straight from an mmproj,
  keeping Q4_0 matrices native, and vision attention runs as batched matrix
  products: an Omni 640×480 image encodes in about 9.5 s instead of 72 s.
  The VL tower uses the same attention. `Lfm3VlConfig.fromOmniJson` parses
  Omni's configuration.

## 0.2.0

- Chat about images with LFM3-VL-2B. `LocalVisionModel` loads a VL
  bundle, and `VisionChatSession` streams replies, reports
  `VisionProgress` and can be cancelled (`VisionRequestCancelled`).
  `ChatImage.encoded` and `ChatImage.fromFile` decode PNG and JPEG (new
  dependency: `image`); `ChatImage.rgb` takes decoded pixels. Images are
  capped at `LocalVisionModel.defaultMaxImageTokens` (1024) unless
  `maxImageTokens` says otherwise. The vision encoder and projector run
  on the CPU; language inference still uses the GPU when it can.
- `ModelStore.install` takes any `InstallableModel`: `ModelSpec` as
  before, prebuilt VL bundles (`VisionModelSpec`), the official checkpoint
  built on device (`VisionCheckpointSpec.lfm3VlQ8`, `.lfm3VlQ4`), the
  paired official QAD GGUFs (`VisionGgufSpec.lfm3VlQadQ4`) and the
  LFM3-Audio Q4_0 bundle (`AudioGgufSpec.lfm3AudioQ4`). Downloads are
  verified before reuse, cancellation is polled while hashing, and a
  killed build no longer leaves staging behind.
- Experimental LFM3-Audio-2B Q4_0 under `package:dianoia/lab.dart`:
  clip and streaming transcription, English LiveASR that keeps recording
  past 30 seconds, speech synthesis with a streaming codec, and
  interleaved voice conversation. Audio is not yet part of the app API.
- LFM3 forward passes accept projected embeddings, and `lab.dart` exports
  the vision and audio internals, the GGUF readers and the vision
  benchmark. `GgufFile.close` is idempotent.
- The Flutter example selects a model, chats about images, and previews
  transcription, speech synthesis and voice conversation; it downloads
  the vision and audio models itself.
- Benchmark vision latency and memory on devices.
- CI builds and tests the native kernels on macOS and Windows, and the
  publish workflow runs CI before it publishes.

## 0.1.1

- The chat template renders LFM3's tool search: tools with
  `defer_loading` stay out of the `<tools>` block, and tool messages bring
  them in through `tool_reference` items, `result.tools` or the
  `additional_tools` field. Consecutive tool messages with one
  `tool_call_id` merge into one response, and tool content may be a
  mapping or a list, as in the model's `chat_template.jinja`.
- `tool/template_oracle.py` records Hugging Face's rendering of these
  cases, and `test/chat_template_test.dart` checks `renderChat` against it
  and against the lab's text oracle.

## 0.1.0

- Import the LFM3 engine from dart-llm-lab (commit e04e7c3): tokenizer,
  chat template, tool-call parser, the forward pass in Dart, Q8 and Q4
  native CPU kernels, and the Metal (Apple) and Vulkan (Android) GPU layers.
- Build the native kernels with a build hook (`hook/build.dart`) into one
  code asset, so `dart run`, `dart test` and Flutter apps get them without
  platform build files. Vulkan shaders ship as precompiled SPIR-V.
- Stream replies: `ChatSession.send(onText:)` sees the text after every
  token and can stop the reply; replies also stop at the model's context.
- Add a Flutter chat example (`example/`), tried on an iPhone 15 Pro Max
  and a Pixel 8; it also builds for macOS.
- Add the on-device benchmark (`tool/device_bench/`). On an iPhone 15 Pro
  Max and a Pixel 8 its results equal dart-llm-lab's.
- Link libm into the Android kernels.
- Give apps `LocalModel`: it finds the bundle's weights, loads the native
  kernels and falls back from the GPU to the CPU kernels on its own.
  `package:dianoia/dianoia.dart` now exports only `LocalModel`,
  `InferenceBackend`, `ChatSession`, `ChatTurn`, `ContextLengthExceeded`
  and the tool-call types; everything else moved to
  `package:dianoia/lab.dart`.
- `ChatSession.send` throws `ContextLengthExceeded` when the prompt leaves
  no room for a reply, and leaves the conversation unchanged when it fails.
- `LocalModel.close()` releases the model's GPU buffers (new
  `lab_gpu_release` in the Metal and Vulkan layers, which reuse freed
  handles) and unmaps the weight cache and `model.safetensors`, whose
  mappings are now reference-counted. A closed model throws `StateError`.
- Metal starts once per process: loading a second model no longer drops
  the first one's buffers.
- Download models: `ModelStore.install` fetches a `ModelSpec`'s files from
  where the model's authors publish them, pinned by revision, size and
  SHA-256, resumes interrupted downloads and builds the bundle on the
  device. `ModelSpec.lfm3Q4` is LFM3-1.7B's QAD Q4_0 build;
  `ModelSpec.fromMirror` fetches the same files from a mirror.
- The GGUF import builds the cache one matrix at a time (peak resident
  memory 2.2 GB to 1.38 GB, the same bytes).
- The chat example offers the download, with the model's size and
  license, and shows its progress.
- Run on Windows x86-64. The CPU kernels have AVX2 twins of the NEON ones
  that give the same matrix products bit for bit, threaded with the
  Windows thread pool (no OpenMP runtime to ship). The Vulkan layer builds
  with MSVC against the Khronos headers in `src/vulkan/include` and opens
  the driver's `vulkan-1.dll` at run time, so no Vulkan SDK is needed and
  the CPU kernels load without a driver. On a Core i3-12100F with a Radeon
  RX 6600 XT: ~22 tok/s decode on the CPU, ~130 tok/s on the GPU.
- On a discrete GPU the logits and captured hidden states live in the
  host's cached memory (`lab_gpu_readback_buffer`): reading the logits from
  the GPU's own memory across PCIe took 150 ms per token.
- Shader sources check out with LF line endings everywhere
  (`.gitattributes`), so `test/shaders_test.dart` passes on Windows.
