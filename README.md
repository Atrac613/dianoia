# dianoia

[![CI](https://github.com/Atrac613/dianoia/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Atrac613/dianoia/actions/workflows/ci.yml)

On-device text, tool calling, image chat and audio in Dart.
dianoia runs **LFM3-1.7B** for text and tools, **LFM3-VL-2B** for image
conversations, and **LFM3-Audio-2B Q4_0** for transcription, speech synthesis
and English voice conversation. **Qwen3**, **Qwen2 / Qwen2.5** (with Q/K/V
biases), **Llama 3 / 3.1 / 3.2** (including Llama 3 RoPE scaling and
`rope_freqs.weight`) and **Gemma 3** (hybrid 5:1 sliding/full attention, dual
RoPE, sandwich norms, GeGLU and SentencePiece BPE) dense checkpoints — tied or
untied — run for text and tool calling from Hugging Face checkpoints or
standalone single-file GGUFs (`Q4_0`, `Q5_0`, `Q8_0`, `Q4_K_M`, `Q5_K_M`,
`Q6_K`, `F16`, `BF16`, `F32`; [Qwen3 support](docs/qwen3_support.md)).

Dart owns the tokenizer, chat template, graph and conversation state. Native
code provides quantized CPU kernels and the Metal/Vulkan language backend.
The vision encoder's linear layers run as quantized products: Q8 (quantized
on the first image and [cached in writable bundles](docs/vision_chat_api.md))
for LFM3-VL, the mmproj's Q4 for LFM3-Omni. When the language model runs on
the GPU, the vision encoder's patchifier, embedding norm, 2D spatial
convolution, attention and feed-forward layers run on the GPU with the
residual stream resident across layers, `Lfm3AudioEncoder` runs its 3-stage
Conv2d downsampling stem, `pre_encode.out` and 17-layer backbone on the GPU
in one command buffer, and `AudioSynthesizer` runs the speech Depthformer on
the GPU while overlapping CPU LiquidCodec decoding with the language model;
otherwise they run in the native CPU kernels.

`package:dianoia/dianoia.dart` is the app API and may change before 1.0.
`package:dianoia/lab.dart` exposes internals without a stability promise.
Audio is part of the app API: `LocalAudioModel.load` opens an installed
`AudioGgufSpec` or `OmniGgufSpec` bundle once and shares it across
single-clip transcription (`transcribe`), streaming English LiveASR
(`startLiveTranscription`), text-to-speech (`synthesize`) and multi-turn
interleaved voice conversation (`conversation`), running the language
backbone, 17-layer audio encoder and speech Depthformer on the GPU where
available. `AudioSynthesizer.load` remains available when an app only needs
text-to-speech, and `encodeSpeechWav` exports mono 24 kHz PCM as WAV. Audio
model installation is available through `ModelStore`. See
[audio implementation notes](docs/lfm3_audio_support.md) and the
[LFM3-Omni-2B Q4_0 research path](docs/lfm3_omni_support.md) (which also
covers photo-plus-voice questions and video research tools). GGUF import covers LFM3, Qwen3, Qwen2 / Qwen2.5, Llama 3 / 3.1 / 3.2 and
Gemma 3 (tied and untied LM heads, across `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`,
`Q5_K`, `Q6_K`, `F16`, `BF16` and `F32`), including standalone single-file
import without a Hugging Face directory for Qwen3, Qwen2.5, Llama 3 and
Gemma 3.

## Try the Flutter example

After installing the [toolchain requirements](#requirements), run from a checkout:

```bash
cd example
flutter pub get
flutter devices
flutter run --profile -d <device-id>
```

The root screen offers these pinned models. Select one and tap **Download**;
weights are downloaded only after that action and run on the device afterwards.

| Model | Preset | Download | After setup |
|---|---|---:|---:|
| LFM3-1.7B, text and tools | `ModelSpec.lfm3Q4` | 1.07 GB | About 1.14 GB |
| Qwen3-0.6B, text and tools | `ModelSpec.qwen3_0_6bQ8` | 0.65 GB | About 0.68 GB |
| Qwen3-1.7B, text and tools | `ModelSpec.qwen3_1_7bQ8` | 1.85 GB | About 1.95 GB |
| LFM3-VL-2B, text and images | `VisionGgufSpec.lfm3VlQadQ4` | 1.45 GB | About 1.54 GB |
| LFM3-Audio-2B, transcription and speech | `AudioGgufSpec.lfm3AudioQ4` | 1.23 GB | About 1.30 GB |
| LFM3-Omni-2B, photo questions, text chat and speech (experimental) | `OmniGgufSpec.lfm3OmniQ4` | 1.34 GB | About 1.41 GB |

Sizes use decimal GB. Allow at least **5 GB free** for VL, **4 GB free** for
Audio or **4.2 GB free** for Omni download and setup, including intermediate
files. An interrupted download resumes when
**Download** is selected again. No weights are bundled with the package.

For VL, attach one PNG, JPEG or HEIC photo and send it with a question or by itself. The app
shows image-analysis stages before the first reply text. Later text questions
retain visual context; **New chat** clears it. History keeps small thumbnails
rather than the full attachment bytes.

The example uses a **256-image-token budget** to reduce CPU encoder work
for camera photos. The library default is **1024**. Smaller budgets retain less
fine detail, including small text. Profile mode uses AOT compilation for physical
iPhone checks and avoids Debug JIT execution. See the
[example guide](example/README.md) for mirrors, sideloading and device details.

### Audio preview

Select **LFM3-Audio-2B Q4_0** and download the model, then choose an audio mode:

| Mode | Languages | Behavior |
|---|---|---|
| Transcription and TTS | Japanese / English; ASR also offers automatic detection | Record up to 30 seconds and transcribe after stopping; generate and play speech from text |
| Voice conversation (English) | English | Record a question, receive text and speech, then record a follow-up using earlier turns as context |
| Live transcription (English) | English | Show text during recording and continue until stopped, with no cumulative 30-second recording cap |
| Live translation (English) | English to Japanese, Chinese, Korean, French, Spanish or German | Show sentence-by-sentence translations during recording. A punctuated sentence is queued once the next word arrives or the transcript stays unchanged for two seconds. |

Voice conversation feeds audio directly to the model and generates interleaved
text and speech. Reply text appears during generation; the complete speech
plays afterwards. **New conversation** clears earlier turns. Questions and
generated speech are limited to 30 seconds each in the preview.

Live transcription updates roughly once per second of audio, plus processing
time. Before about 30 seconds of audio per context, or earlier when its token
budget requires it, the language context restarts while microphone capture and
the audio encoder continue. Earlier text stays visible; continued text starts
a new paragraph. **Stop live transcription** flushes the final audio. Both live
modes allow up to five seconds of queued audio. Other recording modes allow
one second. Capture stops with an error if the queue limit is exceeded.

**LFM3-Omni-2B Q4_0** opens the same preview with an extra **Ask about a
photo** mode: choose a photo, then type a question or record one, and receive
text or (with **Spoken reply**) interleaved text and speech. Transcription,
TTS and voice conversation work as with LFM3-Audio. Both previews offer
English live transcription and live translation. Omni uses its own weights
with LFM3-Audio's live protocol. **Text chat** in the preview's title bar
opens the same installed bundle in the text chat, with an image attachable to
any message. Video input is available through the
[research tools](docs/lfm3_omni_support.md).

Recording and playback stop when the app is backgrounded or the route is left;
they never resume automatically. Audio stays on the device. The preview does
not save recordings or persist conversation history. CPU/Metal inference and
simulated recording flows have automated coverage; physical microphone capture,
mobile audio behavior and listening quality remain manual checks. See the
[audio preview guide](example/README.md#audio-preview),
[implementation notes](docs/lfm3_audio_support.md) and
[long-stream validation](docs/validation/lfm3-audio-live-long-2026-11-03.md).

## What runs where

The figures below are recorded **LFM3-1.7B text** measurements; vision and audio
processing are additional work and are not included.

| Target | CPU kernels | GPU | Measured (LFM3-1.7B, QAD Q4_0, GPU) |
|---|---|---|---|
| macOS, Apple silicon | NEON `sdot`, Grand Central Dispatch | Metal | M2 Max: ~1,270 tok/s prompt, ~150 tok/s decode |
| iOS, A14 or later | NEON `sdot`, Grand Central Dispatch | Metal | iPhone: ~80 tok/s prompt (not measured since the faster Metal prompt kernels), 29.5 tok/s decode, 0.56 s to first token |
| Android, arm64 with dotprod | NEON `sdot`, OpenMP | Vulkan 1.2 (int8 dot products where present) | Pixel 8: ~82 tok/s prompt, ~18 tok/s sustained decode |
| Windows, x86-64 with AVX2 | AVX2, the Windows thread pool | Vulkan 1.2 (Resizable BAR on a discrete GPU) | Radeon RX 6600 XT: ~400-800 tok/s prompt, ~130 tok/s decode |
| Other targets (lab/CLI) | Dart reference paths | none | Public model loaders require native kernels |

Qwen3-0.6B Q8 reads a 512-token prompt at 622 tok/s and decodes at 40-46
tok/s on the iPhone's GPU; it decodes at 30-33 tok/s on the Pixel 8's CPU.
On Android the CPU kernels decode Qwen3 faster than Vulkan and with less
memory, so `InferenceBackend.auto` runs it there; the
[Qwen3 support](docs/qwen3_support.md) page has both phones' figures.

Long contexts stay on the GPU: past what threadgroup memory holds for one
token's scores (about 8,160 keys on Apple GPUs, 4,096 on Vulkan),
attention walks the keys in tiles with an online softmax. On an M2 Max,
Qwen3 Q8 reads a long prompt, then decodes 64 tokens after it, at:

| Model | 16,000 tokens | 32,600 tokens |
|---|---|---|
| Qwen3-0.6B | 286 tok/s prompt, 62.9 tok/s decode | 152 tok/s prompt, 31.8 tok/s decode |
| Qwen3-1.7B | 257 tok/s prompt, 45.3 tok/s decode | 139 tok/s prompt, 23.7 tok/s decode |

The prompt rate is the whole prompt's average, in chunks of 64 tokens, with
the half KV cache; at this length attention takes most of the time.

Apps should check `LocalModel.isSupported` before offering model downloads.

The x86-64 kernels do NEON's float operations in NEON's order, so their
matrix products equal arm64's bit for bit. On its CPU alone (Core
i3-12100F, 4 threads) the Windows PC above prompts at ~26 tok/s and
decodes at ~22 tok/s.

Text state reuse is exact: a checkpoint, in memory or in a state file,
restores the model's state bit for bit. A conversation that continues from
it gives the logits of a run from scratch, up to float32 rounding: Metal adds
up a chunk of tokens in another order than a single token. On the reference
kernels, which do not, `dianoia chatbench` checks the two bit for bit. Warming
the system prompt and tool catalog avoids feeding their tokens again. Recorded
text workloads reached 0.3 s to the first token on a Pixel 8 and 0.56 s on an
iPhone; latency depends on the prompt and hardware.

VL follow-ups reuse projected image features and the language state for the
matching conversation prefix. macOS CPU/Metal image inference and physical
iPhone image chat have been exercised. Android/Vulkan vision conversations
remain unvalidated.
See the [image API guide](docs/vision_chat_api.md) and
[device benchmark report](docs/lfm3_vl_iphone_validation_2026-11-01.md).

## Requirements

- Dart SDK 3.10 or newer (build hooks). Flutter 3.38 or newer for apps.
- A C compiler for the target: Xcode for Apple platforms, the Android NDK
  for Android (Flutter supplies both through its toolchain), Visual Studio
  2022 or its Build Tools with the C++ workload (MSVC) for Windows. No Metal
  compiler, no `glslc` and no Vulkan SDK are needed: Metal shaders compile
  when the GPU starts, the Vulkan shaders ship as SPIR-V, and on Windows
  the Vulkan layer opens the driver's `vulkan-1.dll` at run time against
  headers in `src/vulkan/include`.
- Model weights, supplied separately. The built-in presets use
  [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and
  [LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) and
  [LiquidAI/LFM3-Audio-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF)
  under the LFM Open License v1.0. Review the model license before distribution.
- Run model setup, loading and inference in a worker isolate in Flutter apps.
  Vision stages perform synchronous CPU work and yield between stages.

## Setup

```bash
dart pub get
dart test        # runs the build hook, then checks the kernels it built
```

The first `dart run`, `dart test` or `flutter run` compiles the native
kernels through `hook/build.dart` into one code asset,
`package:dianoia/kernels`, and caches it.

### Installing models

`ModelStore` downloads pinned files, verifies their byte lengths and SHA-256,
resumes partial downloads and prepares a runtime bundle in a background isolate.
The installed bundles are hashed again in full whenever they are loaded, in C with
the CPU's SHA-256 instructions where it has them (about 1 s for 1.4 GB on an M2 Max).
Show the model name, download size and license before the user starts setup.
`spec.fromMirror(url)` changes the host/path while preserving the source pins.

For the example's VL preset, the installer downloads the official **QAD Q4_0
language GGUF** and its paired **BF16 vision/projector GGUF**, plus metadata.
It preserves the language Q4 blocks/scales and adapts the tied Q6_K
embedding/output head to Q8. All conversion runs in Dart/native code on the
device; Python and a full BF16 language checkpoint are not required.

The completed VL bundle is published atomically and source downloads are
removed. `isInstalled` checks its recorded source identity against the requested
QAD pins; `loadBundle` verifies every runtime payload before loading. Existing
QAD installs without the source record require explicit removal and reinstallation.

Qwen3 installs from Qwen's Q8_0 GGUF, whose blocks are the engine's Q8
values with a half scale: installation only rearranges them, with the
download and the bundle on disk at its peak (about 1.4 GB for 0.6B and
3.8 GB for 1.7B).

Other VL installation paths use the same store API:

| Input | API | Preparation |
|---|---|---|
| Official QAD Q4 GGUF pair | `VisionGgufSpec.lfm3VlQadQ4` | Import and pack; example default |
| Original BF16 checkpoint | `VisionCheckpointSpec.lfm3VlQ4` / `lfm3VlQ8` | Download 3.85 GB and quantize; allow about 13 GB free |
| Hosted portable bundle | `VisionModelSpec.fromManifest` | Verify files against an app-supplied trusted manifest |

QAD Q4 and BF16-derived PTQ Q4 have distinct model IDs and weights. See the
[installation guide](docs/vision_chat_api.md#install-the-official-qad-q4-ggufs),
[QAD reference comparison](docs/lfm3_vl_qad_q4_validation_2026-11-01.md) and
[PTQ Q4 comparison](docs/lfm3_vl_q4_validation_2026-11-01.md) for conversion details
and the limits of the small-fixture validation.

## Usage

### Image chat

Provide an application-owned model directory and a readable local PNG/JPEG.
For Flutter, run this work in the model's worker isolate after the user has
approved the download:

```dart
import 'package:dianoia/dianoia.dart';

Future<void> describeImage(String modelsDirectory, String imagePath) async {
  final store = ModelStore(modelsDirectory);
  final spec = VisionGgufSpec.lfm3VlQadQ4;
  if (!store.isInstalled(spec)) {
    await store.install(spec).drain<void>();
  }
  final model = await LocalVisionModel.loadBundle(
    store.bundlePath(spec),
    maxImageTokens: 256, // Same image-token budget as the Flutter example.
  );
  try {
    final chat = model.chat(maxNewTokens: 128);
    final image = await ChatImage.fromFile(imagePath);
    final turn = await chat.send(
      'Describe this image.',
      images: [image],
      onProgress: (progress) {
        print(progress.phase.name);
      },
      onText: (text) {
        print(text); // Cumulative reply, not a token delta.
        return true;
      },
    );
    print(turn.text);
    print((await chat.send('What details stand out?')).text);
    chat.clear(); // Releases visual features and conversation history.
  } finally {
    await model.close();
  }
}
```

`ChatImage.encoded(bytes)` accepts encoded PNG/JPEG bytes; `ChatImage.rgb` accepts
caller-decoded RGB pixels. Encoded input defaults to a 32 MiB limit and a
16,000,000-pixel decode limit, applies JPEG EXIF orientation and composites alpha
over white. HEIC, animation and video are not supported. `maxImageTokens` controls
later model resizing, independently of the decode limits.

`onProgress` reports new-image encoding stages, prompt prefill and generation.
Text-only follow-ups reuse earlier image features and matching language state.
Return `false` from `onText` to keep a partial reply. `chat.cancel()` aborts a
visual turn at a yield boundary and rolls back its draft. Context overflow also
leaves prior history intact.
See the [full image API guide](docs/vision_chat_api.md) for multiple images,
interleaved messages, cancellation and image-budget details.

### Audio (transcription, TTS and voice conversation)

Install `AudioGgufSpec.lfm3AudioQ4` (or `OmniGgufSpec.lfm3OmniQ4`) with
`ModelStore` and open it once with `LocalAudioModel.load`. Run it in a worker
isolate in Flutter apps; only one operation uses the shared language model at
a time:

```dart
import 'dart:io';
import 'dart:typed_data';

import 'package:dianoia/dianoia.dart';

Future<void> runAudio(String modelsDirectory, Float32List pcm16k) async {
  final store = ModelStore(modelsDirectory);
  const spec = AudioGgufSpec.lfm3AudioQ4;
  if (!store.isInstalled(spec)) {
    await store.install(spec).drain<void>();
  }
  final audio = await LocalAudioModel.load(store.bundlePath(spec));
  try {
    // Single-clip ASR (16 kHz mono float PCM).
    final transcript = await audio.transcribe(
      pcm16k,
      language: 'English', // or 'Japanese', or null for auto-detection
      onText: (text) => true,
    );
    print(transcript.text);

    // Streaming English LiveASR.
    final live = await audio.startLiveTranscription(
      onUpdate: (update) => print(update.text),
    );
    await live.addPcm(pcm16k);
    final finalUpdate = await live.finish();
    print(finalUpdate.text);

    // Text-to-speech (24 kHz mono float PCM -> WAV).
    final speech = await audio.synthesize(
      'Hello from dianoia.',
      language: 'en',
      voice: 'male',
    );
    File('hello.wav').writeAsBytesSync(
      encodeSpeechWav(speech.samples, sampleRate: speech.sampleRate),
    );

    // Multi-turn native interleaved voice conversation.
    final voice = audio.conversation();
    final reply = await voice.send(pcm16k, onText: print);
    print('${reply.text} (${reply.seconds.toStringAsFixed(2)} s)');
    voice.close();
  } finally {
    await audio.close();
  }
}
```

Use `audio.cancel()` to abort an active transcription, live session, synthesis
or voice turn (throwing `AudioRequestCancelled`; `AudioSynthesisCancelled`
implements `AudioRequestCancelled`). If your app only needs text-to-speech,
`AudioSynthesizer.load` loads just the language model and speech generator.

### Text and tool calling

Install `ModelSpec.lfm3Q4` with the same store, then use `LocalModel` and
OpenAI-style function definitions:

```dart
import 'package:dianoia/dianoia.dart';

Future<void> textChat(
  String modelsDirectory,
  List<Map<String, Object?>> tools,
) async {
  final store = ModelStore(modelsDirectory);
  const spec = ModelSpec.lfm3Q4;
  if (!store.isInstalled(spec)) {
    await store.install(spec).drain<void>();
  }
  final model = await LocalModel.load(store.bundlePath(spec));
  try {
    final chat = model.chat(system: 'Answer briefly.', tools: tools);
    await chat.warmUp();
    final turn = await chat.send(
      {'role': 'user', 'content': 'Hi!'},
      onText: (text) => true,
    );
    print(turn.reply.content);
    print(turn.reply.toolCalls);
  } finally {
    await model.close();
  }
}
```

Qwen3 installs and loads the same way (`ModelSpec.qwen3_0_6bQ8`).
Its replies are better sampled than greedy, and it can reason before
answering:

```dart
final chat = model.chat(
  tools: tools,
  enableThinking: true, // off by default: a direct answer
  sampling: SamplingParams.qwen3Thinking, // greedy by default
);
final turn = await chat.send({'role': 'user', 'content': 'What is 17 * 23?'});
print(turn.reply.reasoning); // the thinking, separated from the answer
print(turn.reply.content);
```

Tool calls parse into the same `ToolCall`s for both families; Qwen3's JSON
argument values that are not strings arrive as their JSON text.

On Android, `LocalModel.load` with the default `InferenceBackend.auto`
runs Qwen3 on the CPU kernels. Pass `backend: InferenceBackend.gpu` to use
Vulkan anyway: it prefills long prompts about twice as fast but decodes
more slowly.

`send` throws `ContextLengthExceeded` once the prompt outgrows the model context
(by default 4096 tokens for Qwen3, 2048 for Qwen3 on Vulkan and for LFM3), preserving
the conversation. `chat.clear()` starts over. With `enableThinking` and sampling, replies
may run to the end of the context unless `maxNewTokens` says otherwise; otherwise they stop
at 512 tokens.
The library parses tool calls; the app executes the tools and supplies results.

For long reasoning on a small model, the session can bound and check
it. `thinkingBudget` closes reasoning that runs long, `repetitionGuard`
one that loops, and `send` takes three hooks:

- `insert` lets a tool write part of the reply. `Calculator.complete`
  writes the result whenever a line ends in an arithmetic expression and
  `=`.
- `checkLine` checks each line as it ends. A rejected line is sampled
  again, hotter, up to `lineRetries` times.
- `restarts` starts a reply over from the prompt, with a fresh seed,
  when a line fails on every retry.

```dart
final chat = model.chat(
  enableThinking: true,
  thinkingBudget: 4096,
  repetitionGuard: const RepetitionGuard(),
  sampling: SamplingParams.qwen3Thinking,
);
final turn = await chat.send(
  {'role': 'user', 'content': problem},
  insert: Calculator.complete,
  checkLine: (reply) => myCheck(reply), // false rejects the line just ended
  restarts: 4,
);
if (turn.stoppedOnCheck) {
  // No reply got past the check: treat the answer as unknown.
}
```

Retrying a line mostly repeats a mistake the model is sure of; starting
over lets it take another way through the problem. On long word problems,
Qwen3-1.7B went from 38 to 58 right of 60 with a check and restarts. See
[long reasoning](docs/long_reasoning.md) for the canaries and what each
step changed.

A large tool catalog need not fill the context. Mark tools with
`"defer_loading": true` and give the model a search tool of your own: the
deferred tools stay out of the system prompt, and the search tool's reply
brings in the ones it found, as `{"type": "tool_reference", "name": ...}`
items in the tool message's content. Keep every tool, deferred or not, in
`tools`, since a reference renders the definition from there.

`await model.close()` gives back the model's GPU memory and its mappings
of the bundle's files; its conversations then throw `StateError`. The GPU
layer is process-wide, so keep every GPU model of a process in one isolate:
two isolates encoding GPU work at once corrupt each other's command
buffers, and Metal aborts the process.

`package:dianoia/dianoia.dart` is the API for apps. The engine's internals
(the forward pass, kernels and their tuning, quantization, file formats)
are in `package:dianoia/lab.dart`, which the command-line tool and the
benchmarks use and which may change without notice.

`example/example.dart` demonstrates a complete tool round trip. The
[Flutter example](example/README.md) uses a dedicated worker and waits for its
shutdown before opening another model.

### Command line

For a locally imported text bundle:

```bash
dart run dianoia ask --model=path/to/LFM3-1.7B-QAD-Q4 --weights=q4 --gpu \
  --tools=example/weather_tools.json --prompt="Is it raining in Kyoto?"
```

Create that bundle from the official GGUF and matching local metadata:

```bash
dart run dianoia import-gguf --gguf=LFM3-1.7B-QAD-Q4_0.gguf \
  --model=path/to/LFM3-1.7B --out=path/to/LFM3-1.7B-QAD-Q4
```

Qwen3, Qwen2.5, Llama 3 / 3.1 / 3.2 and Gemma 3 GGUFs (`Q8_0`, `Q4_K_M`,
`Q5_K_M`, `Q6_K`, `Q5_0`, `Q4_0`, `F16`, `BF16`, `F32`, tied or untied) import
straight from a single `.gguf` file without `--model` (synthesizing
`config.json` and `tokenizer.json` from the GGUF metadata, including
SentencePiece BPE for Gemma 3), or with `--model=HF_DIR` to use the Hugging
Face metadata and compare imported weights. Pass `--weights=q4` or
`--weights=q8` to override the auto-detected cache format:

```bash
dart run dianoia import-gguf --gguf=Qwen3-0.6B-Q8_0.gguf \
  --out=build/qwen3-gguf
dart run dianoia import-gguf --gguf=qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --out=build/qwen25-q4
dart run dianoia import-gguf --gguf=Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --out=build/llama32-q4
dart run dianoia import-gguf --gguf=google_gemma-3-1b-it-Q4_K_M.gguf \
  --out=build/gemma3-1b
```

The BF16 checkpoint itself can also be renamed into the engine's layout,
quantized on first load and packed, which is how the float32 validation
runs:

```bash
dart run dianoia import-hf --model=path/to/Qwen3-0.6B --out=build/qwen3
dart run dianoia ask --model=build/qwen3 --weights=q8 --gpu --think \
  --temperature=0.6 --top-k=20 --top-p=0.95 --prompt="What is 17 * 23?"
dart run dianoia pack --model=build/qwen3 --out=build/qwen3-bundle --weights=q8
```

For an installed portable VL bundle:

```bash
dart run dianoia vision-bench --bundle=path/to/vl-bundle --image=photo.jpg \
  --prompt="Describe this image." --backend=auto --max-seq=2048 \
  --max-image-tokens=256 --runs=1 --out=vision-result.json
```

| Commands | Purpose |
|---|---|
| `ask`, `toolbench`, `chatbench` | Text/tool chat and latency checks |
| `import-gguf`, `import-hf`, `pack` | Import or package a text runtime bundle |
| `import-vl-backbone`, `pack-vl` | Prepare a BF16 VL backbone and portable Q8/Q4 bundle |
| `vision-run` | Raw-RGB vision inference and reference dumps |
| `vision-bench` | Verified load, image decoding, fresh/follow-up latency and process memory |
| `run`, `selftest` | Token-ID inference and tokenizer/template verification |

Command flags are documented at the top of [bin/dianoia.dart](bin/dianoia.dart).
The [VL integration notes](docs/lfm3_vl_support.md) cover local checkpoint
preparation; the [benchmark guide](docs/lfm3_vl_device_benchmark.md) covers desktop
and dedicated-device measurements.
Experimental [control vectors](docs/control_vectors.md) (activation
steering on the CPU and GPU, lab API) come with
`tool/control_vector_extract.dart` and `tool/control_vector_probe.dart`; they
change the model's output, so keep them off for benchmarks and parity checks.

## Development

```bash
dart format .
dart analyze
dart test
tool/compile_shaders.sh   # after editing src/vulkan/shaders (needs the NDK)
tool/lab_parity.sh        # bit-for-bit against dart-llm-lab (macOS)
```

| Path | Contents |
|---|---|
| `lib/src/` | Dart model graph, text/image sessions, vision processing, tokenizer, tool calls and FFI bindings |
| `src/c/` | CPU kernels (NEON, and AVX2 on x86-64): Q8 and Q4 matrix products, attention, file mapping |
| `src/metal/` | The Metal layer and its shader source |
| `src/vulkan/` | The Vulkan layer, its GLSL shaders, their committed SPIR-V and the Vulkan headers for Windows |
| `hook/build.dart` | Compiles the kernels for the target into the code asset |
| `bin/dianoia.dart` | The command-line tool |
| `tool/` | Shader compilation, the lab parity check and the chat-template oracle |
| `tool/device_bench/` | The on-device benchmark app and its iPhone and Android round trips |
| `example/` | The Flutter chat app and a command-line example |

`tool/lab_parity.sh` is the safety net while the lab's code becomes a
library: it runs the lab's CLI and this one on the lab's reference prompts,
on the CPU and on the GPU with Q8 and Q4 weights, and requires every hidden
state, logit and token to match byte for byte. On the GPU it runs the
reference matrix kernels (`--reference-gemm`); the faster ones Metal uses by
default round differently, and `test/gpu_matrix_chunks_test.dart` holds them
to the reference.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `dianoia has no native kernels for ...` | The target is not arm64 macOS, iOS or Android, or x86-64 Windows on a CPU with AVX2, FMA and F16C (Haswell, Zen or later). The quantized weights need the native kernels. |
| `LocalModel.backend` is `cpu` | No Metal device, or no Vulkan 1.2 device with buffer device addresses; on Windows also no `vulkan-1.dll`, or a discrete GPU without Resizable BAR (the buffers live in the part of its memory the CPU can map). `InferenceBackend.auto` fell back to the CPU kernels. `InferenceBackend.gpu` throws instead. On Android, `auto` also runs Qwen3 on the CPU, where it decodes faster ([Qwen3 support](docs/qwen3_support.md)). |
| `--max-seq=N is too long for GPU attention` | The GPU library predates tiled attention (a `--gpu-lib` from elsewhere, such as the lab's): its attention keeps one score per key in threadgroup memory, about 8,160 keys on Apple GPUs and 4,096 on Vulkan. Use the package's kernels or lower `contextLength`. The package's own kernels attend by tiles of keys past that, so Qwen3 runs at 16,384 or 32,768 tokens on the GPU. |
| Edited C or Metal code has no effect | Hook outputs are cached under `.dart_tool/`; delete `.dart_tool/hooks_runner` and run again. |
| A camera photo takes a long time before the first reply | Encoding grows with the image's tokens, and on the CPU backend it all runs on the CPU. Use `onProgress` and a lower `maxImageTokens` budget (the example uses 256); finer image detail costs more work. |
| QAD model exists but `isInstalled` is false | Check that the requested model ID and source pins match. A legacy bundle without `qad_source.json` must be explicitly removed and reinstalled. |
| Physical iPhone Debug build exits with `SIGBUS` in JIT memory | Reproduce with `flutter run --profile` to separate AOT app behavior from Debug JIT/debugger failures; keep the app installed to preserve partial downloads. |
| `test/shaders_test.dart` fails | A shader changed without its SPIR-V. Run `tool/compile_shaders.sh`. |

## Origin

dianoia is the engine of dart-llm-lab, a research project that built an
LLM inference engine in Dart one measured step at a time (GEMV, SIMD,
quantization, the forward pass checked layer by layer against
`transformers`, native kernels, Metal, Vulkan, iPhone and Pixel). The
import is commit `e04e7c3` of that repository; its history, measurements
and reference tools stay there.

## License

MIT for this package's code. Model weights carry their own licenses.
