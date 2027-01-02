import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dianoia/lab.dart';

import 'gguf_fixture.dart';
import 'synthetic_tokenizer.dart';
import 'synthetic_vision.dart';

const _h = 32, _heads = 4, _kvHeads = 2, _layers = 2, _vocab = 272;

/// Writes a tiny random Qwen3 checkpoint, in Hugging Face's layout and
/// with bf16 weights, to [dir].
void writeSyntheticQwen3(
  String dir, {
  bool tieWordEmbeddings = true,
  int hiddenSize = _h,
  int vocabSize = _vocab,
}) {
  final headDim = hiddenSize ~/ _heads;
  final hf = Directory(dir)..createSync(recursive: true);
  File('${hf.path}/config.json').writeAsStringSync(
    jsonEncode({
      'model_type': 'qwen3',
      'hidden_act': 'silu',
      'hidden_size': hiddenSize,
      'intermediate_size': 2 * hiddenSize,
      'num_attention_heads': _heads,
      'num_key_value_heads': _kvHeads,
      'head_dim': headDim,
      'num_hidden_layers': _layers,
      'vocab_size': vocabSize,
      'rms_norm_eps': 1e-6,
      'rope_theta': 1000000,
      'rope_scaling': null,
      'tie_word_embeddings': tieWordEmbeddings,
      'attention_bias': false,
      'use_sliding_window': false,
      'eos_token_id': 1,
    }),
  );
  final shapes = <String, Object?>{
    'model.embed_tokens.weight': [vocabSize, hiddenSize],
    'model.norm.weight': [hiddenSize],
  };
  if (!tieWordEmbeddings) {
    shapes['lm_head.weight'] = [vocabSize, hiddenSize];
  }
  for (var i = 0; i < _layers; i++) {
    final p = 'model.layers.$i.';
    shapes['${p}input_layernorm.weight'] = [hiddenSize];
    shapes['${p}post_attention_layernorm.weight'] = [hiddenSize];
    shapes['${p}self_attn.q_proj.weight'] = [_heads * headDim, hiddenSize];
    shapes['${p}self_attn.k_proj.weight'] = [_kvHeads * headDim, hiddenSize];
    shapes['${p}self_attn.v_proj.weight'] = [_kvHeads * headDim, hiddenSize];
    shapes['${p}self_attn.o_proj.weight'] = [hiddenSize, _heads * headDim];
    shapes['${p}self_attn.q_norm.weight'] = [headDim];
    shapes['${p}self_attn.k_norm.weight'] = [headDim];
    shapes['${p}mlp.gate_proj.weight'] = [2 * hiddenSize, hiddenSize];
    shapes['${p}mlp.up_proj.weight'] = [2 * hiddenSize, hiddenSize];
    shapes['${p}mlp.down_proj.weight'] = [hiddenSize, 2 * hiddenSize];
  }
  writeSyntheticVisionWeights(
    '${hf.path}/model.safetensors',
    shapes,
    bf16: true,
  );
  writeSyntheticTokenizer(hf.path);
  File('${hf.path}/LICENSE').writeAsStringSync('Synthetic test weights.\n');
}

/// GGUF names of the Hugging Face tensors in a Qwen3 layer.
const _ggufNames = {
  'input_layernorm': 'attn_norm',
  'post_attention_layernorm': 'ffn_norm',
  'self_attn.q_proj': 'attn_q',
  'self_attn.k_proj': 'attn_k',
  'self_attn.v_proj': 'attn_v',
  'self_attn.o_proj': 'attn_output',
  'self_attn.q_norm': 'attn_q_norm',
  'self_attn.k_norm': 'attn_k_norm',
  'mlp.gate_proj': 'ffn_gate',
  'mlp.up_proj': 'ffn_up',
  'mlp.down_proj': 'ffn_down',
};

/// Writes the checkpoint [writeSyntheticQwen3] made in [hfDir] to [path] as
/// llama.cpp lays out a Qwen3 GGUF. By default matrices use Q8_0 and
/// vectors use F32; [typeFor] may override the GGUF type per tensor name.
void writeSyntheticQwen3Gguf(
  String hfDir,
  String path, {
  GgufType Function(String ggufName, List<int> shape)? typeFor,
}) {
  final c = TextModelConfig.load(hfDir);
  final st = SafetensorsFile.open('$hfDir/model.safetensors');
  try {
    final tensors = <(String, List<int>, GgufType, Uint8List)>[];
    for (final MapEntry(key: name, value: info) in st.tensors.entries) {
      final values = st.readF32(name, info.shape);
      final layer = RegExp(
        r'^model\.layers\.(\d+)\.(.+)\.weight$',
      ).firstMatch(name);
      final ggufName = switch (name) {
        'model.embed_tokens.weight' => 'token_embd.weight',
        'lm_head.weight' => 'output.weight',
        'model.norm.weight' => 'output_norm.weight',
        _ => 'blk.${layer![1]}.${_ggufNames[layer[2]]!}.weight',
      };
      final type =
          typeFor?.call(ggufName, info.shape) ??
          (info.shape.length == 1 ? GgufType.f32 : GgufType.q8_0);
      tensors.add((
        ggufName,
        info.shape,
        type,
        _encodeGgufTensor(values, type),
      ));
    }
    writeTestGguf(path, {
      'general.architecture': 'qwen3',
      'qwen3.block_count': c.numLayers,
      'qwen3.embedding_length': c.hiddenSize,
      'qwen3.attention.head_count': c.numHeads,
      'qwen3.attention.head_count_kv': c.numKvHeads,
      'qwen3.attention.key_length': c.headDim,
      'qwen3.rope.freq_base': c.fullRope.theta,
      'qwen3.attention.layer_norm_rms_epsilon': c.normEps,
    }, tensors);
  } finally {
    st.close();
  }
}

Uint8List _encodeGgufTensor(Float32List values, GgufType type) =>
    switch (type) {
      GgufType.f32 => values.buffer.asUint8List(),
      GgufType.f16 => encodeF16(values),
      GgufType.bf16 => encodeBf16(values),
      GgufType.q4_0 => quantizeQ4_0(values),
      GgufType.q5_0 => quantizeQ5_0(values),
      GgufType.q8_0 => quantizeQ8_0(values),
      GgufType.q4K => quantizeQ4K(values),
      GgufType.q5K => quantizeQ5K(values),
      GgufType.q6K => quantizeQ6K(values),
    };

Uint8List encodeF16(Float32List values) {
  final out = Uint8List(values.length * 2);
  final view = ByteData.sublistView(out);
  for (var i = 0; i < values.length; i++) {
    view.setUint16(2 * i, _toHalf(values[i]), Endian.little);
  }
  return out;
}

Uint8List encodeBf16(Float32List values) {
  final out = Uint8List(values.length * 2);
  final view = ByteData.sublistView(out);
  final words = Uint32List.view(
    values.buffer,
    values.offsetInBytes,
    values.length,
  );
  for (var i = 0; i < values.length; i++) {
    view.setUint16(2 * i, words[i] >> 16, Endian.little);
  }
  return out;
}

Uint8List quantizeQ4_0(Float32List values) {
  final out = Uint8List(values.length ~/ 32 * 18);
  final view = ByteData.sublistView(out);
  for (var b = 0; b < values.length ~/ 32; b++) {
    var max = 0.0;
    for (var k = 0; k < 32; k++) {
      final v = values[32 * b + k];
      if (v.abs() > max.abs()) max = v;
    }
    final d = max / -8;
    final half = _toHalf(d);
    view.setUint16(18 * b, half, Endian.little);
    final actualD = halfToDouble(half);
    for (var k = 0; k < 16; k++) {
      final q0 = actualD == 0
          ? 8
          : (values[32 * b + k] / actualD + 8.5).floor().clamp(0, 15);
      final q1 = actualD == 0
          ? 8
          : (values[32 * b + k + 16] / actualD + 8.5).floor().clamp(0, 15);
      out[18 * b + 2 + k] = q0 | (q1 << 4);
    }
  }
  return out;
}

Uint8List quantizeQ5_0(Float32List values) {
  final blocks = values.length ~/ 32;
  final out = Uint8List(blocks * 22);
  final view = ByteData.sublistView(out);
  for (var b = 0; b < blocks; b++) {
    var max = 0.0;
    for (var k = 0; k < 32; k++) {
      final v = values[32 * b + k];
      if (v.abs() > max.abs()) max = v;
    }
    final half = _toHalf(max / -16);
    view.setUint16(22 * b, half, Endian.little);
    final d = halfToDouble(half);
    var qh = 0;
    for (var j = 0; j < 16; j++) {
      final q0 = d == 0
          ? 16
          : (values[32 * b + j] / d + 16.5).floor().clamp(0, 31);
      final q1 = d == 0
          ? 16
          : (values[32 * b + j + 16] / d + 16.5).floor().clamp(0, 31);
      out[22 * b + 6 + j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
      if (q0 >= 16) qh |= 1 << j;
      if (q1 >= 16) qh |= 1 << (j + 16);
    }
    view.setUint32(22 * b + 2, qh, Endian.little);
  }
  return out;
}

Uint8List quantizeQ4K(Float32List values) {
  final blocks = values.length ~/ 256;
  final out = Uint8List(blocks * 144);
  final view = ByteData.sublistView(out);
  final subScales = Float64List(8);
  final subMins = Float64List(8);
  final sc = Uint8List(8);
  final mn = Uint8List(8);
  for (var b = 0; b < blocks; b++) {
    final base = b * 144;
    var maxS = 0.0, maxM = 0.0;
    for (var sb = 0; sb < 8; sb++) {
      var lo = 0.0, hi = 0.0;
      for (var k = 0; k < 32; k++) {
        final v = values[b * 256 + sb * 32 + k];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      subScales[sb] = (hi - lo) / 15.0;
      subMins[sb] = -lo;
      if (subScales[sb] > maxS) maxS = subScales[sb];
      if (subMins[sb] > maxM) maxM = subMins[sb];
    }
    final dHalf = _toHalf(maxS / 63.0);
    final dminHalf = _toHalf(maxM / 63.0);
    view.setUint16(base, dHalf, Endian.little);
    view.setUint16(base + 2, dminHalf, Endian.little);
    final d = halfToDouble(dHalf);
    final dmin = halfToDouble(dminHalf);
    for (var sb = 0; sb < 8; sb++) {
      sc[sb] = d == 0 ? 0 : (subScales[sb] / d).round().clamp(0, 63);
      mn[sb] = dmin == 0 ? 0 : (subMins[sb] / dmin).round().clamp(0, 63);
    }
    _packScaleMinK4(out, base + 4, sc, mn);
    for (var g = 0; g < 4; g++) {
      final d1 = d * sc[2 * g], m1 = dmin * mn[2 * g];
      final d2 = d * sc[2 * g + 1], m2 = dmin * mn[2 * g + 1];
      for (var l = 0; l < 32; l++) {
        final v1 = values[b * 256 + 64 * g + l];
        final v2 = values[b * 256 + 64 * g + 32 + l];
        final q1 = d1 == 0 ? 0 : ((v1 + m1) / d1).round().clamp(0, 15);
        final q2 = d2 == 0 ? 0 : ((v2 + m2) / d2).round().clamp(0, 15);
        out[base + 16 + 32 * g + l] = q1 | (q2 << 4);
      }
    }
  }
  return out;
}

Uint8List quantizeQ5K(Float32List values) {
  final blocks = values.length ~/ 256;
  final out = Uint8List(blocks * 176);
  final view = ByteData.sublistView(out);
  final subScales = Float64List(8);
  final subMins = Float64List(8);
  final sc = Uint8List(8);
  final mn = Uint8List(8);
  for (var b = 0; b < blocks; b++) {
    final base = b * 176;
    var maxS = 0.0, maxM = 0.0;
    for (var sb = 0; sb < 8; sb++) {
      var lo = 0.0, hi = 0.0;
      for (var k = 0; k < 32; k++) {
        final v = values[b * 256 + sb * 32 + k];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      subScales[sb] = (hi - lo) / 31.0;
      subMins[sb] = -lo;
      if (subScales[sb] > maxS) maxS = subScales[sb];
      if (subMins[sb] > maxM) maxM = subMins[sb];
    }
    final dHalf = _toHalf(maxS / 63.0);
    final dminHalf = _toHalf(maxM / 63.0);
    view.setUint16(base, dHalf, Endian.little);
    view.setUint16(base + 2, dminHalf, Endian.little);
    final d = halfToDouble(dHalf);
    final dmin = halfToDouble(dminHalf);
    for (var sb = 0; sb < 8; sb++) {
      sc[sb] = d == 0 ? 0 : (subScales[sb] / d).round().clamp(0, 63);
      mn[sb] = dmin == 0 ? 0 : (subMins[sb] / dmin).round().clamp(0, 63);
    }
    _packScaleMinK4(out, base + 4, sc, mn);
    for (var g = 0; g < 4; g++) {
      final d1 = d * sc[2 * g], m1 = dmin * mn[2 * g];
      final d2 = d * sc[2 * g + 1], m2 = dmin * mn[2 * g + 1];
      final u1 = 1 << (2 * g);
      final u2 = 1 << (2 * g + 1);
      for (var l = 0; l < 32; l++) {
        final v1 = values[b * 256 + 64 * g + l];
        final v2 = values[b * 256 + 64 * g + 32 + l];
        final q1 = d1 == 0 ? 0 : ((v1 + m1) / d1).round().clamp(0, 31);
        final q2 = d2 == 0 ? 0 : ((v2 + m2) / d2).round().clamp(0, 31);
        out[base + 48 + 32 * g + l] = (q1 & 0x0f) | ((q2 & 0x0f) << 4);
        if (q1 >= 16) out[base + 16 + l] |= u1;
        if (q2 >= 16) out[base + 16 + l] |= u2;
      }
    }
  }
  return out;
}

void _packScaleMinK4(Uint8List out, int base, Uint8List sc, Uint8List mn) {
  for (var j = 0; j < 4; j++) {
    out[base + j] = sc[j] & 63;
    out[base + j + 4] = mn[j] & 63;
  }
  for (var j = 4; j < 8; j++) {
    out[base + j + 4] = (sc[j] & 0x0f) | ((mn[j] & 0x0f) << 4);
    out[base + j - 4] |= (sc[j] >> 4) << 6;
    out[base + j] |= (mn[j] >> 4) << 6;
  }
}

Uint8List quantizeQ6K(Float32List values) {
  final blocks = values.length ~/ 256;
  final out = Uint8List(blocks * 210);
  final view = ByteData.sublistView(out);
  final subScales = Float64List(16);
  final sc = Int8List(16);
  for (var b = 0; b < blocks; b++) {
    final base = b * 210;
    var maxS = 0.0;
    for (var sb = 0; sb < 16; sb++) {
      var maxAbs = 0.0;
      for (var k = 0; k < 16; k++) {
        maxAbs = math.max(maxAbs, values[b * 256 + sb * 16 + k].abs());
      }
      subScales[sb] = maxAbs / 31.0;
      if (subScales[sb] > maxS) maxS = subScales[sb];
    }
    final dHalf = _toHalf(maxS / 127.0);
    view.setUint16(base + 208, dHalf, Endian.little);
    final d = halfToDouble(dHalf);
    for (var sb = 0; sb < 16; sb++) {
      sc[sb] = d == 0 ? 0 : (subScales[sb] / d).round().clamp(-127, 127);
      view.setInt8(base + 192 + sb, sc[sb]);
    }
    for (var half = 0; half < 2; half++) {
      final y = b * 256 + half * 128;
      final ql = base + half * 64;
      final qh = base + 128 + half * 32;
      final s = half * 8;
      for (var l = 0; l < 32; l++) {
        final i = l ~/ 16;
        int quant(double v, int sVal) {
          final step = d * sVal;
          return step == 0 ? 32 : (v / step).round().clamp(-32, 31) + 32;
        }

        final q1 = quant(values[y + l], sc[s + i]);
        final q2 = quant(values[y + l + 32], sc[s + i + 2]);
        final q3 = quant(values[y + l + 64], sc[s + i + 4]);
        final q4 = quant(values[y + l + 96], sc[s + i + 6]);
        out[ql + l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
        out[ql + l + 32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
        out[qh + l] =
            ((q1 >> 4) & 3) |
            (((q2 >> 4) & 3) << 2) |
            (((q3 >> 4) & 3) << 4) |
            (((q4 >> 4) & 3) << 6);
      }
    }
  }
  return out;
}

/// ggml's quantize_row_q8_0, with the half scale rounded toward zero.
Uint8List quantizeQ8_0(Float32List values) {
  final out = Uint8List(values.length ~/ 32 * 34);
  final view = ByteData.sublistView(out);
  for (var b = 0; b < values.length ~/ 32; b++) {
    var max = 0.0;
    for (var k = 0; k < 32; k++) {
      max = values[32 * b + k].abs() > max ? values[32 * b + k].abs() : max;
    }
    final half = _toHalf(max / 127);
    view.setUint16(34 * b, half, Endian.little);
    final d = halfToDouble(half);
    for (var k = 0; k < 32; k++) {
      final q = d == 0 ? 0 : (values[32 * b + k] / d).round().clamp(-127, 127);
      view.setInt8(34 * b + 2 + k, q);
    }
  }
  return out;
}

int _toHalf(double v) {
  final bits = (ByteData(4)..setFloat32(0, v)).getUint32(0);
  final exponent = (bits >> 23 & 0xff) - 127 + 15;
  if (exponent <= 0) return 0;
  return (bits >> 16 & 0x8000) | exponent << 10 | (bits >> 13 & 0x3ff);
}
