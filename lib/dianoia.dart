/// On-device LLM inference orchestrated in Dart, on native CPU kernels and
/// a Metal or Vulkan GPU layer compiled by the package's build hook.
///
/// Install a model with a [ModelStore], load its bundle with
/// [LocalModel.load] and talk to it through a [ChatSession] from
/// [LocalModel.chat]:
///
/// ```dart
/// final store = ModelStore(dir);
/// await store.install(ModelSpec.lfm3Q4).drain<void>();
/// final model = await LocalModel.load(store.bundlePath(ModelSpec.lfm3Q4));
/// final chat = model.chat(system: 'Answer briefly.');
/// final turn = await chat.send({'role': 'user', 'content': 'Hi!'});
/// print(turn.reply.content);
/// ```
///
/// Decoded RGB image conversations use [LocalVisionModel], [ChatImage] and
/// [VisionChatSession]. Install prebuilt VL bundles with [VisionModelSpec] and
/// [ModelStore.install], or build the official checkpoint on device with
/// [VisionCheckpointSpec.lfm3VlQ8], or import paired official QAD GGUFs with
/// [VisionGgufSpec.lfm3VlQadQ4]. Load it with [LocalVisionModel.loadBundle]. The vision
/// encoder's patchifier, embedding norm, 2D convolution, attention and
/// feed-forward layers follow the language model onto the GPU, as does
/// [AudioSynthesizer]'s speech Depthformer (with LiquidCodec kept on the CPU
/// to overlap with language decoding). Use [ChatImage.encoded] or [ChatImage.fromFile]
/// for PNG/JPEG input, or [ChatImage.rgb] for caller-decoded pixels.
/// [AudioGgufSpec.lfm3AudioQ4] and [OmniGgufSpec.lfm3OmniQ4] install speech
/// models. Load a shared audio model with [LocalAudioModel.load] for
/// single-clip transcription ([LocalAudioModel.transcribe]), streaming
/// LiveASR ([LocalAudioModel.startLiveTranscription]), text-to-speech
/// ([LocalAudioModel.synthesize]), and interleaved voice conversations
/// ([LocalAudioModel.conversation]). For speech synthesis alone, use
/// [AudioSynthesizer.load], and save PCM waveforms with [encodeSpeechWav].
/// `package:dianoia/lab.dart` exposes the engine's internals.
library;

export 'src/audio_conversation.dart' show AudioConversationReply;
export 'src/audio_gguf.dart' show Lfm3SpeechVariant;
export 'src/audio_synthesis.dart'
    show
        AudioRequestCancelled,
        AudioSynthesisCancelled,
        AudioSynthesisResult,
        AudioSynthesizer,
        encodeSpeechWav,
        renderAudioTtsPrompt;
export 'src/calculator.dart';
export 'src/chat_session.dart'
    show ChatSession, ChatTurn, ContextLengthExceeded;
export 'src/local_audio_model.dart'
    show
        AudioTranscriptionResult,
        LiveTranscriptionSession,
        LiveTranscriptionUpdate,
        LocalAudioModel,
        VoiceConversationSession;
export 'src/local_model.dart'
    hide LocalModelControlVector, LocalVisionModelControlVector;
export 'src/model_store.dart';
export 'src/repetition.dart';
export 'src/sampler.dart' show SamplingParams;
export 'src/tool_calls.dart';
export 'src/vision_session.dart'
    show
        ChatImage,
        VisionChatSession,
        VisionRequestCancelled,
        VisionProgress,
        VisionPhase;
