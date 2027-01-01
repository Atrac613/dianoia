/// CPU reference frontend for the official LFM3-Audio-2B checkpoint.
///
/// Accepts finite mono float PCM at 16 kHz. Resampling, file decoding and
/// microphone capture belong to the caller. No model weights are needed.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'native.dart';

/// One clip's normalized log-mel features in [mel bin, frame] order.
final class AudioFeatures {
  AudioFeatures._(this.values, this.frames);

  /// Copies already normalized [128, frames] log-mel values.
  factory AudioFeatures.fromLogMel(Float32List values, {required int frames}) {
    if (frames < 0 ||
        values.length != Lfm3AudioFrontend.melBins * frames ||
        values.any((x) => !x.isFinite)) {
      throw ArgumentError('expected finite [128, frames] log-mel features');
    }
    return AudioFeatures._(Float32List.fromList(values), frames);
  }

  final Float32List values;
  final int frames;
  int get melBins => Lfm3AudioFrontend.melBins;

  /// Length after the encoder's three stride-2 downsampling convolutions.
  int get encoderTokens => (frames + 7) ~/ 8;
}

/// Fixed preprocessing contract of LFM3-Audio-2B format version 1.
///
/// Uses a periodic Hann window, uncentered 400-point real FFT, power spectrum,
/// 128 area-normalized Slaney filters, log10 floor -12 and (x + 4) / 4.
/// Runs in native threads when [NativeKernels] are loaded, and falls back to
/// the same 400-point mixed-radix FFT in Dart.
final class Lfm3AudioFrontend {
  static const sampleRate = 16000;
  static const melBins = 128;
  static const windowSize = 400;
  static const hopSize = 160;
  static const _bins = windowSize ~/ 2 + 1;
  static const _sqrtHalf = 0.70710678118654752440084436210485;
  static const _c1 = 0.30901699437494742410229341718282;
  static const _c2 = -0.80901699437494742410229341718282;
  static const _s1 = 0.95105651629515357211643933337938;
  static const _s2 = 0.58778525229247312916870595463907;

  late final Float32List _window = Float32List.fromList([
    for (var i = 0; i < windowSize; i++)
      0.5 - 0.5 * math.cos(2 * math.pi * i / windowSize),
  ]);
  late final Float64List _twCos = Float64List.fromList([
    for (var i = 0; i < windowSize; i++) math.cos(2 * math.pi * i / windowSize),
  ]);
  late final Float64List _twSin = Float64List.fromList([
    for (var i = 0; i < windowSize; i++) math.sin(2 * math.pi * i / windowSize),
  ]);
  late final (Int32List, Int32List, Float32List) _sparseFilters =
      _makeSparseFilters();

  /// Number of frames after right-padding a clip to include its last sample.
  static int frameCount(int samples) {
    if (samples < 0) throw ArgumentError.value(samples, 'samples');
    return samples <= windowSize
        ? 1
        : 1 + (samples - windowSize + hopSize - 1) ~/ hopSize;
  }

  AudioFeatures extract(Float32List pcm, {required int samplingRate}) {
    _validate(pcm, samplingRate);
    return _extract(pcm, frameCount(pcm.length));
  }

  /// Independent stream state; the immutable tables are shared by streams.
  Lfm3AudioFeatureStream startStream() => Lfm3AudioFeatureStream._(this);

  void _validate(Float32List pcm, int samplingRate) {
    if (samplingRate != sampleRate) {
      throw ArgumentError.value(samplingRate, 'samplingRate', 'expected 16000');
    }
    for (final sample in pcm) {
      if (!sample.isFinite) {
        throw ArgumentError('PCM samples must be finite');
      }
    }
  }

  AudioFeatures _extract(Float32List pcm, int frames) {
    if (frames == 0) return AudioFeatures._(Float32List(0), 0);
    final (starts, offsets, weights) = _sparseFilters;
    if (NativeKernels.isLoaded && NativeKernels.instance.audioFeatures) {
      return AudioFeatures._(
        nativeAudioLogMel(
          pcm,
          window: _window,
          filterStarts: starts,
          filterOffsets: offsets,
          filterWeights: weights,
          frames: frames,
          hopSize: hopSize,
        ),
        frames,
      );
    }
    return _extractDart(pcm, frames, starts, offsets, weights);
  }

  AudioFeatures _extractDart(
    Float32List pcm,
    int frames,
    Int32List filterStarts,
    Int32List filterOffsets,
    Float32List filterWeights,
  ) {
    final out = Float32List(melBins * frames);
    final windowed = Float32List(windowSize);
    final zr = Float64List(200), zi = Float64List(200);
    final t1r = Float64List(200), t1i = Float64List(200);
    final t2r = Float64List(200), t2i = Float64List(200);
    final ur = Float64List(8), ui = Float64List(8);
    final vr = Float64List(5), vi = Float64List(5);
    final power = Float32List(_bins);
    final twCos = _twCos, twSin = _twSin;
    for (var t = 0; t < frames; t++) {
      final base = t * hopSize;
      for (var i = 0; i < windowSize; i++) {
        final s = base + i;
        windowed[i] = s < pcm.length ? pcm[s] * _window[i] : 0;
      }
      for (var n = 0; n < 200; n++) {
        zr[n] = windowed[2 * n];
        zi[n] = windowed[2 * n + 1];
      }

      // Stage 1: 25 radix-8 DFTs across stride 25, then W_200^(c * n0).
      for (var n0 = 0; n0 < 25; n0++) {
        _fft8(zr, zi, n0, 25, ur, ui);
        t1r[n0 * 8] = ur[0];
        t1i[n0 * 8] = ui[0];
        for (var c = 1; c < 8; c++) {
          final idx = ((c * n0) % 200) * 2;
          final wr = twCos[idx], wi = -twSin[idx];
          t1r[n0 * 8 + c] = ur[c] * wr - ui[c] * wi;
          t1i[n0 * 8 + c] = ur[c] * wi + ui[c] * wr;
        }
      }

      // Stage 2: 40 radix-5 DFTs across stride 40, then W_25^(b * a).
      for (var a = 0; a < 5; a++) {
        for (var c = 0; c < 8; c++) {
          _fft5(t1r, t1i, a * 8 + c, 40, vr, vi);
          t2r[c * 5 + a] = vr[0];
          t2i[c * 5 + a] = vi[0];
          for (var b = 1; b < 5; b++) {
            final idx = ((b * a * 8) % 200) * 2;
            final wr = twCos[idx], wi = -twSin[idx];
            final dst = (b * 8 + c) * 5 + a;
            t2r[dst] = vr[b] * wr - vi[b] * wi;
            t2i[dst] = vr[b] * wi + vi[b] * wr;
          }
        }
      }

      // Stage 3: 40 radix-5 DFTs across contiguous blocks of 5.
      for (var b = 0; b < 5; b++) {
        for (var c = 0; c < 8; c++) {
          final src = (b * 8 + c) * 5;
          _fft5(t2r, t2i, src, 1, vr, vi);
          for (var a = 0; a < 5; a++) {
            final k = c + 8 * b + 40 * a;
            zr[k] = vr[a];
            zi[k] = vi[a];
          }
        }
      }

      // Unpack 200-point complex Z into 201 real-DFT power spectrum bins.
      final dc = zr[0] + zi[0];
      final nyq = zr[0] - zi[0];
      power[0] = dc * dc;
      power[200] = nyq * nyq;
      power[100] = zr[100] * zr[100] + zi[100] * zi[100];
      for (var k = 1; k < 100; k++) {
        final k2 = 200 - k;
        final ar = zr[k], ai = zi[k];
        final br = zr[k2], bi = -zi[k2];
        final er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
        final or = 0.5 * (ai - bi), oi = -0.5 * (ar - br);
        final wr = twCos[k], wi = -twSin[k];
        final tr = wr * or - wi * oi;
        final ti = wr * oi + wi * or;
        final xkr = er + tr, xki = ei + ti;
        final x2r = er - tr, x2i = ei - ti;
        power[k] = xkr * xkr + xki * xki;
        power[k2] = x2r * x2r + x2i * x2i;
      }

      for (var m = 0; m < melBins; m++) {
        final start = filterStarts[m];
        final lo = filterOffsets[m], hi = filterOffsets[m + 1];
        var energy = 0.0;
        for (var j = lo; j < hi; j++) {
          energy += filterWeights[j] * power[start + j - lo];
        }
        final log = energy <= 1e-12 ? -12.0 : math.log(energy) / math.ln10;
        out[m * frames + t] = (log + 4) / 4;
      }
    }
    return AudioFeatures._(out, frames);
  }

  static void _fft8(
    Float64List inR,
    Float64List inI,
    int offset,
    int stride,
    Float64List outR,
    Float64List outI,
  ) {
    final a0r = inR[offset], a0i = inI[offset];
    final a1r = inR[offset + stride], a1i = inI[offset + stride];
    final a2r = inR[offset + 2 * stride], a2i = inI[offset + 2 * stride];
    final a3r = inR[offset + 3 * stride], a3i = inI[offset + 3 * stride];
    final a4r = inR[offset + 4 * stride], a4i = inI[offset + 4 * stride];
    final a5r = inR[offset + 5 * stride], a5i = inI[offset + 5 * stride];
    final a6r = inR[offset + 6 * stride], a6i = inI[offset + 6 * stride];
    final a7r = inR[offset + 7 * stride], a7i = inI[offset + 7 * stride];

    final et0r = a0r + a4r, et0i = a0i + a4i;
    final et1r = a0r - a4r, et1i = a0i - a4i;
    final et2r = a2r + a6r, et2i = a2i + a6i;
    final et3r = a2r - a6r, et3i = a2i - a6i;
    final e0r = et0r + et2r, e0i = et0i + et2i;
    final e2r = et0r - et2r, e2i = et0i - et2i;
    final e1r = et1r + et3i, e1i = et1i - et3r;
    final e3r = et1r - et3i, e3i = et1i + et3r;

    final ot0r = a1r + a5r, ot0i = a1i + a5i;
    final ot1r = a1r - a5r, ot1i = a1i - a5i;
    final ot2r = a3r + a7r, ot2i = a3i + a7i;
    final ot3r = a3r - a7r, ot3i = a3i - a7i;
    final o0r = ot0r + ot2r, o0i = ot0i + ot2i;
    final o2r = ot0r - ot2r, o2i = ot0i - ot2i;
    final o1r = ot1r + ot3i, o1i = ot1i - ot3r;
    final o3r = ot1r - ot3i, o3i = ot1i + ot3r;

    outR[0] = e0r + o0r;
    outI[0] = e0i + o0i;
    outR[4] = e0r - o0r;
    outI[4] = e0i - o0i;

    final w1r = _sqrtHalf * (o1r + o1i);
    final w1i = _sqrtHalf * (o1i - o1r);
    outR[1] = e1r + w1r;
    outI[1] = e1i + w1i;
    outR[5] = e1r - w1r;
    outI[5] = e1i - w1i;

    final w2r = o2i;
    final w2i = -o2r;
    outR[2] = e2r + w2r;
    outI[2] = e2i + w2i;
    outR[6] = e2r - w2r;
    outI[6] = e2i - w2i;

    final w3r = _sqrtHalf * (o3i - o3r);
    final w3i = _sqrtHalf * (-o3r - o3i);
    outR[3] = e3r + w3r;
    outI[3] = e3i + w3i;
    outR[7] = e3r - w3r;
    outI[7] = e3i - w3i;
  }

  static void _fft5(
    Float64List inR,
    Float64List inI,
    int offset,
    int stride,
    Float64List outR,
    Float64List outI,
  ) {
    final v0r = inR[offset], v0i = inI[offset];
    final v1r = inR[offset + stride], v1i = inI[offset + stride];
    final v2r = inR[offset + 2 * stride], v2i = inI[offset + 2 * stride];
    final v3r = inR[offset + 3 * stride], v3i = inI[offset + 3 * stride];
    final v4r = inR[offset + 4 * stride], v4i = inI[offset + 4 * stride];

    final t1r = v1r + v4r, t1i = v1i + v4i;
    final t2r = v2r + v3r, t2i = v2i + v3i;
    final d1r = v1r - v4r, d1i = v1i - v4i;
    final d2r = v2r - v3r, d2i = v2i - v3i;

    outR[0] = v0r + t1r + t2r;
    outI[0] = v0i + t1i + t2i;

    final m1r = v0r + _c1 * t1r + _c2 * t2r;
    final m1i = v0i + _c1 * t1i + _c2 * t2i;
    final m2r = v0r + _c2 * t1r + _c1 * t2r;
    final m2i = v0i + _c2 * t1i + _c1 * t2i;

    final u1r = _s1 * d1i + _s2 * d2i;
    final u1i = -(_s1 * d1r + _s2 * d2r);
    final u2r = _s2 * d1i - _s1 * d2i;
    final u2i = -(_s2 * d1r - _s1 * d2r);

    outR[1] = m1r + u1r;
    outI[1] = m1i + u1i;
    outR[4] = m1r - u1r;
    outI[4] = m1i - u1i;
    outR[2] = m2r + u2r;
    outI[2] = m2i + u2i;
    outR[3] = m2r - u2r;
    outI[3] = m2i - u2i;
  }

  static (Int32List, Int32List, Float32List) _makeSparseFilters() {
    const linearScale = 200.0 / 3;
    final logStep = math.log(6.4) / 27;
    double hzToMel(double hz) =>
        hz < 1000 ? hz / linearScale : 15 + math.log(hz / 1000) / logStep;
    double melToHz(double mel) =>
        mel < 15 ? linearScale * mel : 1000 * math.exp(logStep * (mel - 15));
    final maxMel = hzToMel(sampleRate / 2);
    final edges = [
      for (var i = 0; i < melBins + 2; i++) melToHz(maxMel * i / (melBins + 1)),
    ];
    final starts = Int32List(melBins);
    final offsets = Int32List(melBins + 1);
    final weights = <double>[];
    final row = Float32List(_bins);
    for (var m = 0; m < melBins; m++) {
      final area = 2 / (edges[m + 2] - edges[m]);
      var first = -1, last = -1;
      for (var k = 0; k < _bins; k++) {
        final hz = k * sampleRate / windowSize;
        final lower = (hz - edges[m]) / (edges[m + 1] - edges[m]);
        final upper = (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1]);
        final w = math.max(0.0, math.min(lower, upper)) * area;
        row[k] = w;
        if (row[k] > 0) {
          if (first < 0) first = k;
          last = k;
        }
      }
      if (first >= 0) {
        starts[m] = first;
        for (var k = first; k <= last; k++) {
          weights.add(row[k]);
        }
      }
      offsets[m + 1] = weights.length;
    }
    return (starts, offsets, Float32List.fromList(weights));
  }
}

/// Incremental frontend retaining only overlapping, unconsumed PCM samples.
///
/// Concatenate returned frames along the time axis. Only [finish] pads the
/// tail; frames from an intermediate chunk may be empty. This state covers
/// feature extraction only, not the audio encoder's lookahead or caches.
final class Lfm3AudioFeatureStream {
  Lfm3AudioFeatureStream._(this._frontend);

  final Lfm3AudioFrontend _frontend;
  Float32List _pending = Float32List(0);
  int _samples = 0;
  int _frames = 0;
  bool _finished = false;

  AudioFeatures add(Float32List pcm, {required int samplingRate}) =>
      _add(pcm, samplingRate, false);

  AudioFeatures finish() =>
      _add(Float32List(0), Lfm3AudioFrontend.sampleRate, true);

  AudioFeatures _add(Float32List pcm, int samplingRate, bool finalChunk) {
    if (_finished) throw StateError('Audio feature stream is finalized');
    _frontend._validate(pcm, samplingRate);
    final buffer = Float32List(_pending.length + pcm.length)
      ..setAll(0, _pending)
      ..setAll(_pending.length, pcm);
    final total = _samples + pcm.length;
    final count = finalChunk
        ? Lfm3AudioFrontend.frameCount(total) - _frames
        : buffer.length < Lfm3AudioFrontend.windowSize
        ? 0
        : 1 +
              (buffer.length - Lfm3AudioFrontend.windowSize) ~/
                  Lfm3AudioFrontend.hopSize;
    final features = _frontend._extract(buffer, count);
    _pending = finalChunk
        ? Float32List(0)
        : buffer.sublist(count * Lfm3AudioFrontend.hopSize);
    _samples = total;
    _frames += count;
    _finished = finalChunk;
    return features;
  }
}
