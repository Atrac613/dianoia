/// Byte-level BPE (LFM3, Qwen3, Qwen2, Llama 3) and SentencePiece BPE
/// (Gemma 3) tokenizers, loaded from `tokenizer.json`.
///
/// Encoding runs four stages:
///
/// 1. Added tokens (`<|im_start|>`, `<start_of_turn>`, ...) are cut out of
///    the text first, leftmost-longest via a prefix trie.
/// 2. For byte-level BPE, plain segments are split by the pre-tokenizer regex,
///    UTF-8 bytes are mapped through GPT-2's byte-to-unicode table, and BPE
///    merges apply by rank (or whole-piece lookup with `ignore_merges`).
/// 3. For SentencePiece BPE, spaces map to `▁` (U+2581), adjacent runes merge
///    by SentencePiece score (or BPE rank), and unmapped code points fall back
///    to UTF-8 byte tokens (`<0x00>`..`<0xFF>`).
///
/// Known gaps: Dart's `\s` (JavaScript semantics) and the Oniguruma `\s`
/// used by tokenizers disagree on U+0085 and U+FEFF, neither of which
/// appears in the oracle corpora. Qwen3's NFC normalizer is not applied:
/// Dart has no Unicode normalization, so text in another normalization form
/// (decomposed accents, such as 'e' followed by U+0301) encodes to
/// different, still decodable, tokens. Keyboards and most sources produce
/// NFC already.
library;

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

/// Older name of [BpeTokenizer], from when LFM3 was the only family.
typedef Lfm3Tokenizer = BpeTokenizer;

final class _TrieNode {
  final Map<int, _TrieNode> children = {};
  String? content;
}

final class _MergeCand {
  const _MergeCand(this.left, this.right, this.score, this.mergedLen);
  final int left, right, mergedLen;

  /// Higher priority wins (SentencePiece score, or negated BPE merge rank).
  final double score;

  bool beats(_MergeCand other) =>
      score > other.score || (score == other.score && left < other.left);
}

final class _MergeHeap {
  final List<_MergeCand> _items = [];

  bool get isNotEmpty => _items.isNotEmpty;

  void push(_MergeCand item) {
    _items.add(item);
    var i = _items.length - 1;
    while (i > 0) {
      final parent = (i - 1) >> 1;
      if (!_items[i].beats(_items[parent])) break;
      final tmp = _items[parent];
      _items[parent] = _items[i];
      _items[i] = tmp;
      i = parent;
    }
  }

  _MergeCand pop() {
    final top = _items.first;
    final last = _items.removeLast();
    if (_items.isNotEmpty) {
      _items[0] = last;
      var i = 0;
      final n = _items.length;
      while (true) {
        final l = (i << 1) + 1;
        final r = l + 1;
        var best = i;
        if (l < n && _items[l].beats(_items[best])) best = l;
        if (r < n && _items[r].beats(_items[best])) best = r;
        if (best == i) break;
        final tmp = _items[best];
        _items[best] = _items[i];
        _items[i] = tmp;
        i = best;
      }
    }
    return top;
  }
}

final class BpeTokenizer {
  BpeTokenizer._(
    this._vocab,
    this._ranks,
    this._added,
    this._special,
    this._pieceOf,
    this._pretokenizer,
    this._ignoreMerges, {
    bool isSentencePiece = false,
    bool addSpacePrefix = false,
    Float32List? spmScores,
    List<int>? byteTokens,
    Map<int, int>? byteOfToken,
    int? unkId,
  }) : _isSentencePiece = isSentencePiece,
       _addSpacePrefix = addSpacePrefix,
       _spmScores = spmScores,
       _byteTokens = byteTokens,
       _byteOfToken = byteOfToken,
       _unkId = unkId;

  /// VL bundles normally copy the checkpoint tokenizer into the backbone.
  /// Validate both files, but build the vocabulary only once when they match.
  factory BpeTokenizer.load(String modelDir, {String? validateCopyIn}) {
    final source = File('$modelDir/tokenizer.json').readAsStringSync();
    final tokenizer = BpeTokenizer._parse(source);
    if (validateCopyIn != null) {
      final copy = File('$validateCopyIn/tokenizer.json').readAsStringSync();
      if (copy != source) BpeTokenizer._parse(copy);
    }
    return tokenizer;
  }

  factory BpeTokenizer._parse(String source) {
    final json = jsonDecode(source) as Map<String, Object?>;
    final model = json['model'] as Map<String, Object?>;
    final modelType = model['type'];
    final addedTokens = ((json['added_tokens'] as List?) ?? const [])
        .cast<Map<String, Object?>>();
    final added = <String, int>{
      for (final token in addedTokens)
        token['content'] as String: token['id'] as int,
    };
    final special = <int>{
      for (final token in addedTokens)
        if (token['special'] == true) token['id'] as int,
    };

    final isSpm =
        modelType == 'SentencePiece' ||
        (modelType == 'BPE' && model['byte_fallback'] == true);
    if (isSpm) {
      final vocab = (model['vocab'] as Map<String, Object?>)
          .cast<String, int>();
      final ranks = <String, int>{};
      Float32List? spmScores;
      if (modelType == 'SentencePiece') {
        final rawScores = model['scores'] as List?;
        if (rawScores == null) {
          throw const FormatException(
            'tokenizer.json: SentencePiece model lacks scores',
          );
        }
        spmScores = Float32List(rawScores.length);
        for (var i = 0; i < rawScores.length; i++) {
          spmScores[i] = (rawScores[i] as num).toDouble();
        }
      } else {
        final merges = model['merges'] as List? ?? const [];
        for (var i = 0; i < merges.length; i++) {
          final merge = merges[i];
          final key = merge is List
              ? '${merge[0]} ${merge[1]}'
              : merge as String;
          ranks.putIfAbsent(key, () => i);
        }
      }
      final pieceOf = <int, String>{
        for (final MapEntry(:key, :value) in vocab.entries) value: key,
        for (final MapEntry(:key, :value) in added.entries) value: key,
      };
      final byteTokens = List<int>.filled(256, -1);
      final byteOfToken = <int, int>{};
      var foundBytes = 0;
      for (var b = 0; b < 256; b++) {
        final hex = b.toRadixString(16).toUpperCase().padLeft(2, '0');
        final id = vocab['<0x$hex>'];
        if (id != null) {
          byteTokens[b] = id;
          byteOfToken[id] = b;
          foundBytes++;
        }
      }
      final unkToken = model['unk_token'] as String?;
      final unkId = unkToken == null
          ? (added['<unk>'] ?? vocab['<unk>'])
          : (added[unkToken] ?? vocab[unkToken]);
      return BpeTokenizer._(
        vocab,
        ranks,
        added,
        special,
        pieceOf,
        null,
        false,
        isSentencePiece: true,
        addSpacePrefix: model['add_space_prefix'] == true,
        spmScores: spmScores,
        byteTokens: foundBytes == 256 ? byteTokens : null,
        byteOfToken: foundBytes > 0 ? byteOfToken : null,
        unkId: unkId,
      );
    }

    if (modelType != 'BPE') {
      throw const FormatException('tokenizer.json: expected byte-level BPE');
    }
    final normalizer = json['normalizer'] as Map<String, Object?>?;
    if (normalizer != null && normalizer['type'] != 'NFC') {
      throw FormatException(
        'tokenizer.json: unsupported normalizer ${normalizer['type']}',
      );
    }
    final vocab = (model['vocab'] as Map<String, Object?>).cast<String, int>();
    final ranks = <String, int>{};
    final merges = model['merges'] as List;
    for (var i = 0; i < merges.length; i++) {
      final merge = merges[i];
      // Newer files store [left, right]; older ones "left right".
      final key = merge is List ? '${merge[0]} ${merge[1]}' : merge as String;
      ranks.putIfAbsent(key, () => i);
    }
    final pieceOf = <int, String>{
      for (final MapEntry(:key, :value) in vocab.entries) value: key,
      for (final MapEntry(:key, :value) in added.entries) value: key,
    };
    return BpeTokenizer._(
      vocab,
      ranks,
      added,
      special,
      pieceOf,
      _pretokenizerOf(json['pre_tokenizer']),
      model['ignore_merges'] == true,
    );
  }

  /// The regex of the pre-tokenizer's Split step: one of the two this
  /// engine knows, whose `(?i:...)` group it spells out with character
  /// classes because Dart's RegExp has no inline flags.
  static RegExp _pretokenizerOf(Object? preTokenizer) {
    String? pattern;
    if (preTokenizer case {
      'type': 'Sequence',
      'pretokenizers': [
        {
          'type': 'Split',
          'pattern': {'Regex': final String regex},
          'behavior': 'Isolated',
          'invert': false,
        },
        {'type': 'ByteLevel', 'add_prefix_space': false, 'use_regex': false},
      ],
    }) {
      pattern = regex;
    }
    final digits = switch (pattern) {
      _lfm3Pattern => r'\p{N}{1,3}',
      _qwen2Pattern => r'\p{N}',
      _ => throw const FormatException(
        'tokenizer.json: unsupported pre-tokenizer',
      ),
    };
    return RegExp(
      r"'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])"
      r'|[^\r\n\p{L}\p{N}]?\p{L}+'
      '|$digits'
      r'| ?[^\s\p{L}\p{N}]+[\r\n]*'
      r'|\s*[\r\n]+'
      r'|\s+(?!\S)'
      r'|\s+',
      unicode: true,
    );
  }

  static const _lfm3Pattern =
      r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| "
      r'?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  static const _qwen2Pattern =
      r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| "
      r'?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+';

  final Map<String, int> _vocab;

  /// Merge rank keyed by "left right". Byte-level symbols never contain a
  /// raw space (0x20 maps to 'Ġ'), so the space is an unambiguous separator.
  final Map<String, int> _ranks;
  final Map<String, int> _added;

  /// Ids of added tokens marked special (skipped by [decode] on request).
  final Set<int> _special;
  final Map<int, String> _pieceOf;
  final RegExp? _pretokenizer;

  /// Whether a piece found whole in the vocabulary skips the merges.
  final bool _ignoreMerges;
  final bool _isSentencePiece;
  final bool _addSpacePrefix;
  final Float32List? _spmScores;
  final List<int>? _byteTokens;
  final Map<int, int>? _byteOfToken;
  final int? _unkId;
  final Map<String, List<int>> _cache = {};

  late final _TrieNode _addedTrie = () {
    final root = _TrieNode();
    for (final content in _added.keys) {
      if (content.isEmpty) continue;
      var node = root;
      for (var i = 0; i < content.length; i++) {
        node = node.children.putIfAbsent(content.codeUnitAt(i), _TrieNode.new);
      }
      node.content = content;
    }
    return root;
  }();

  static final List<String> _byteToChar = _buildByteToChar();
  static final Map<int, int> _charToByte = {
    for (var b = 0; b < 256; b++) _byteToChar[b].codeUnitAt(0): b,
  };

  /// Id of an added token such as `<|im_end|>`, or null.
  int? addedTokenId(String content) => _added[content];

  /// The first added token spelled out in [text], or null. [encode] turns
  /// such spellings into control tokens, so text that must stay plain (a
  /// typed question, a replayed answer) is checked with this first.
  /// For SentencePiece tokenizers, only special control tokens are flagged
  /// (user-defined whitespace/markup tokens like `\n` or `  ` stay plain).
  String? addedTokenIn(String text) {
    for (var i = 0; i < text.length; i++) {
      if (_addedAt(text, i) case final match?) {
        if (!_isSentencePiece || _special.contains(_added[match])) return match;
      }
    }
    return null;
  }

  List<int> encode(String text) {
    final ids = <int>[];
    var plainStart = 0;
    var i = 0;
    var atStart = true;
    while (i < text.length) {
      final match = _addedAt(text, i);
      if (match == null) {
        i++;
        continue;
      }
      if (i > plainStart) {
        _encodePlain(text.substring(plainStart, i), ids, atStart: atStart);
        atStart = false;
      }
      ids.add(_added[match]!);
      if (_special.contains(_added[match])) atStart = true;
      i += match.length;
      plainStart = i;
    }
    if (plainStart < text.length) {
      _encodePlain(text.substring(plainStart), ids, atStart: atStart);
    }
    return ids;
  }

  /// The text of [ids]; with [skipSpecialTokens], without the added tokens
  /// marked special (`<|im_end|>`, `<end_of_turn>`, but not Qwen3's `<think>`).
  String decode(List<int> ids, {bool skipSpecialTokens = false}) {
    final bytes = <int>[];
    if (_isSentencePiece) {
      final byteMap = _byteOfToken;
      for (final id in ids) {
        if (skipSpecialTokens && _special.contains(id)) continue;
        if (byteMap != null) {
          final b = byteMap[id];
          if (b != null) {
            bytes.add(b);
            continue;
          }
        }
        final piece = _pieceOf[id];
        if (piece == null) continue;
        if (_added.containsKey(piece)) {
          bytes.addAll(utf8.encode(piece));
        } else {
          bytes.addAll(utf8.encode(piece.replaceAll('\u2581', ' ')));
        }
      }
      return utf8.decode(bytes, allowMalformed: true);
    }
    for (final id in ids) {
      if (skipSpecialTokens && _special.contains(id)) continue;
      final piece = _pieceOf[id];
      if (piece == null) continue;
      if (_added.containsKey(piece)) {
        bytes.addAll(utf8.encode(piece));
        continue;
      }
      for (final unit in piece.codeUnits) {
        bytes.add(_charToByte[unit] ?? 0x3f);
      }
    }
    return utf8.decode(bytes, allowMalformed: true);
  }

  String? _addedAt(String text, int i) {
    var node = _addedTrie;
    String? best;
    for (var j = i; j < text.length; j++) {
      final next = node.children[text.codeUnitAt(j)];
      if (next == null) break;
      node = next;
      if (node.content != null) best = node.content;
    }
    return best;
  }

  void _encodePlain(String text, List<int> ids, {required bool atStart}) {
    if (text.isEmpty) return;
    if (_isSentencePiece) {
      _encodeSentencePiece(text, ids, atStart: atStart);
      return;
    }
    final pretokenizer = _pretokenizer!;
    var last = 0;
    for (final match in pretokenizer.allMatches(text)) {
      // The pattern covers every character, but keep any gap as a piece
      // rather than dropping text silently.
      if (match.start > last) {
        ids.addAll(_bpe(text.substring(last, match.start)));
      }
      ids.addAll(_bpe(match[0]!));
      last = match.end;
    }
    if (last < text.length) ids.addAll(_bpe(text.substring(last)));
  }

  void _encodeSentencePiece(
    String text,
    List<int> ids, {
    required bool atStart,
  }) {
    final replaced = text.replaceAll(' ', '\u2581');
    final normalized = _addSpacePrefix && atStart
        ? '\u2581$replaced'
        : replaced;
    final syms = <String>[
      for (final rune in normalized.runes) String.fromCharCode(rune),
    ];
    final n = syms.length;
    if (n == 0) return;

    final prev = Int32List(n);
    final next = Int32List(n);
    final alive = Uint8List(n);
    for (var i = 0; i < n; i++) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
      alive[i] = 1;
    }

    final heap = _MergeHeap();
    final scores = _spmScores;
    void tryPush(int l, int r) {
      if (l < 0 || r < 0) return;
      final merged = '${syms[l]}${syms[r]}';
      if (scores != null) {
        final id = _vocab[merged];
        if (id != null && id < scores.length) {
          heap.push(_MergeCand(l, r, scores[id], merged.length));
        }
      } else {
        final rank = _ranks['${syms[l]} ${syms[r]}'];
        if (rank != null) {
          heap.push(_MergeCand(l, r, -rank.toDouble(), merged.length));
        }
      }
    }

    for (var i = 0; i + 1 < n; i++) {
      tryPush(i, i + 1);
    }

    while (heap.isNotEmpty) {
      final cand = heap.pop();
      final l = cand.left, r = cand.right;
      if (alive[l] == 0 ||
          alive[r] == 0 ||
          next[l] != r ||
          syms[l].length + syms[r].length != cand.mergedLen) {
        continue;
      }
      syms[l] = '${syms[l]}${syms[r]}';
      alive[r] = 0;
      final nr = next[r];
      next[l] = nr;
      if (nr >= 0) prev[nr] = l;
      tryPush(prev[l], l);
      tryPush(l, nr);
    }

    final bytesMap = _byteTokens;
    for (var i = 0; i >= 0; i = next[i]) {
      final sym = syms[i];
      final id = _vocab[sym];
      if (id != null) {
        ids.add(id);
      } else if (bytesMap != null) {
        for (final b in utf8.encode(sym)) {
          ids.add(bytesMap[b]);
        }
      } else if (_unkId != null) {
        ids.add(_unkId);
      } else {
        throw StateError('symbol ${jsonEncode(sym)} has no vocabulary id');
      }
    }
  }

  List<int> _bpe(String piece) {
    final cached = _cache[piece];
    if (cached != null) return cached;
    final mapped = StringBuffer();
    for (final b in utf8.encode(piece)) {
      mapped.write(_byteToChar[b]);
    }
    final word = mapped.toString();
    if (_ignoreMerges) {
      final whole = _vocab[word];
      if (whole != null) return _cache[piece] = [whole];
    }

    var symbols = [
      for (final unit in word.codeUnits) String.fromCharCode(unit),
    ];
    while (symbols.length > 1) {
      var bestRank = -1;
      var bestLeft = '';
      var bestRight = '';
      for (var i = 0; i + 1 < symbols.length; i++) {
        final rank = _ranks['${symbols[i]} ${symbols[i + 1]}'];
        if (rank != null && (bestRank < 0 || rank < bestRank)) {
          bestRank = rank;
          bestLeft = symbols[i];
          bestRight = symbols[i + 1];
        }
      }
      if (bestRank < 0) break;
      // Merge every occurrence of the best pair, left to right.
      final merged = <String>[];
      for (var i = 0; i < symbols.length; i++) {
        if (i + 1 < symbols.length &&
            symbols[i] == bestLeft &&
            symbols[i + 1] == bestRight) {
          merged.add(bestLeft + bestRight);
          i++;
        } else {
          merged.add(symbols[i]);
        }
      }
      symbols = merged;
    }
    final ids = [
      for (final symbol in symbols)
        _vocab[symbol] ??
            (throw StateError(
              'symbol ${jsonEncode(symbol)} has no vocabulary id',
            )),
    ];
    return _cache[piece] = ids;
  }

  /// GPT-2's bytes_to_unicode: printable bytes map to themselves, the rest
  /// to code points from 256 upward, in byte order.
  static List<String> _buildByteToChar() {
    bool printable(int b) =>
        (b >= 0x21 && b <= 0x7e) ||
        (b >= 0xa1 && b <= 0xac) ||
        (b >= 0xae && b <= 0xff);
    var next = 256;
    return [
      for (var b = 0; b < 256; b++)
        String.fromCharCode(printable(b) ? b : next++),
    ];
  }
}
