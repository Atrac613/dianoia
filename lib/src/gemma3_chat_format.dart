/// Gemma 3 chat template (`<bos><start_of_turn>user\n...<end_of_turn>\n`)
/// and response parser.
library;

import 'dart:convert';

import 'chat_format.dart';
import 'tool_calls.dart';

/// Gemma 3 instruct chat format.
///
/// Matches Google's official `tokenizer.chat_template`: prepends an optional
/// system message onto the first user turn separated by `\n\n`, maps
/// `assistant` to `model`, wraps each turn in
/// `<start_of_turn>{role}\n{content}<end_of_turn>\n`, and opens generation
/// with `<start_of_turn>model\n`.
final class Gemma3ChatFormat implements ChatFormat {
  const Gemma3ChatFormat();

  @override
  String render(
    List<Map<String, Object?>> messages, {
    List<Map<String, Object?>>? tools,
    bool addGenerationPrompt = true,
    bool enableThinking = true,
  }) {
    final buf = StringBuffer('<bos>');
    var index = 0;
    final systemParts = <String>[];
    if (messages.isNotEmpty && messages[0]['role'] == 'system') {
      final content = _extractText(messages[0]['content']);
      if (content.isNotEmpty) systemParts.add(content);
      index = 1;
    }
    if (tools != null && tools.isNotEmpty) {
      final toolDefs = jsonEncode([
        for (final t in tools)
          if (t['defer_loading'] != true) t,
      ]);
      systemParts.add(
        'You have access to the following tools. To call a tool, respond with '
        'a JSON object {"name": "...", "arguments": {...}} inside a '
        '```tool_call``` code block:\n$toolDefs',
      );
    }
    final firstUserPrefix = systemParts.isEmpty
        ? ''
        : '${systemParts.join('\n\n')}\n\n';
    var firstTurn = true;
    for (var i = index; i < messages.length; i++) {
      final msg = messages[i];
      final rawRole = msg['role'] as String? ?? 'user';
      final role = switch (rawRole) {
        'assistant' => 'model',
        'tool' => 'user',
        _ => rawRole,
      };
      var content = _extractText(msg['content']).trim();
      if (rawRole == 'tool') {
        final name = msg['name'];
        content = name is String && name.isNotEmpty
            ? 'Tool result ($name): $content'
            : 'Tool result: $content';
      } else if (rawRole == 'assistant' && msg['tool_calls'] is List) {
        final calls = (msg['tool_calls'] as List).cast<Map<String, Object?>>();
        final blocks = <String>[
          if (content.isNotEmpty) content,
          for (final c in calls)
            '```tool_call\n${jsonEncode(_formatCall(c))}\n```',
        ];
        content = blocks.join('\n');
      }
      buf
        ..write('<start_of_turn>')
        ..write(role)
        ..write('\n')
        ..write(firstTurn ? firstUserPrefix : '')
        ..write(content)
        ..write('<end_of_turn>\n');
      firstTurn = false;
    }
    if (addGenerationPrompt) {
      buf.write('<start_of_turn>model\n');
    }
    return buf.toString();
  }

  static Map<String, Object?> _formatCall(Map<String, Object?> call) {
    final fn = call['function'] as Map<String, Object?>? ?? call;
    return {'name': fn['name'], 'arguments': fn['arguments']};
  }

  static String _extractText(Object? content) {
    if (content is String) return content;
    if (content is List) {
      final buf = StringBuffer();
      for (final item in content) {
        if (item is Map) {
          if (item['type'] == 'text' && item['text'] is String) {
            buf.write(item['text']);
          }
        }
      }
      return buf.toString();
    }
    return '';
  }

  static final _toolBlock = RegExp(
    r'```(?:tool_call|json)?\s*\n([\s\S]*?)\n```',
  );

  @override
  AssistantReply parseReply(String text) {
    final calls = <ToolCall>[];
    final cleaned = StringBuffer();
    var last = 0;
    for (final m in _toolBlock.allMatches(text)) {
      final parsed = _tryParseCall(m[1]!.trim());
      if (parsed != null) {
        cleaned.write(text.substring(last, m.start));
        calls.add(parsed);
        last = m.end;
      }
    }
    cleaned.write(text.substring(last));
    final content = cleaned.toString().trim();
    if (calls.isEmpty) {
      final bare = _tryParseCall(content);
      if (bare != null) {
        return AssistantReply('', '', [bare]);
      }
    }
    return AssistantReply('', content, calls);
  }

  static ToolCall? _tryParseCall(String raw) {
    if (!raw.startsWith('{') || !raw.endsWith('}')) return null;
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! Map<String, Object?>) return null;
      final name = decoded['name'];
      final args = decoded['arguments'];
      if (name is! String || name.isEmpty || args is! Map) return null;
      return ToolCall(name, {
        for (final MapEntry(:key, :value) in args.entries)
          '$key': value is String ? value : jsonEncode(value),
      });
    } on FormatException {
      return null;
    }
  }
}
