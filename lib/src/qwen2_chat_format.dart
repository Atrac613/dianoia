/// Qwen2 / Qwen2.5 Instruct chat template and reply parser.
///
/// Uses ChatML (`<|im_start|>role\ncontent<|im_end|>\n`) with the same
/// `<tools>` / `<tool_call>` / `<tool_response>` syntax as Qwen3, without
/// Qwen3's `<think>` reasoning block.
library;

import 'dart:convert';

import 'chat_format.dart';
import 'chat_template.dart' show pyJsonDumps;
import 'tool_calls.dart';

const qwen2DefaultSystem =
    'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';

final class Qwen2ChatFormat implements ChatFormat {
  const Qwen2ChatFormat();

  @override
  String render(
    List<Map<String, Object?>> messages, {
    List<Map<String, Object?>>? tools,
    bool addGenerationPrompt = true,
    bool enableThinking = true,
  }) => renderQwen2Chat(
    messages,
    tools: tools,
    addGenerationPrompt: addGenerationPrompt,
  );

  @override
  AssistantReply parseReply(String text) => parseQwen2Reply(text);
}

/// Renders a conversation in Qwen2 / Qwen2.5's ChatML format.
String renderQwen2Chat(
  List<Map<String, Object?>> messages, {
  List<Map<String, Object?>>? tools,
  bool addGenerationPrompt = true,
}) {
  final out = StringBuffer();
  final firstIsSystem =
      messages.isNotEmpty && messages.first['role'] == 'system';
  final systemText = firstIsSystem
      ? '${messages.first['content'] ?? ''}'
      : qwen2DefaultSystem;
  if (tools != null && tools.isNotEmpty) {
    out.write('<|im_start|>system\n$systemText\n\n');
    out.write(
      '# Tools\n\nYou may call one or more functions to assist with the user '
      'query.\n\nYou are provided with function signatures within '
      '<tools></tools> XML tags:\n<tools>',
    );
    for (final tool in tools) {
      out.write('\n${pyJsonDumps(tool)}');
    }
    out.write(
      '\n</tools>\n\nFor each function call, return a json object with '
      'function name and arguments within <tool_call></tool_call> XML '
      'tags:\n<tool_call>\n{"name": <function-name>, "arguments": '
      '<args-json-object>}\n</tool_call><|im_end|>\n',
    );
  } else {
    out.write('<|im_start|>system\n$systemText<|im_end|>\n');
  }

  for (var i = firstIsSystem ? 1 : 0; i < messages.length; i++) {
    final m = messages[i];
    final role = m['role'];
    final content = m['content'] is String ? m['content'] as String : '';
    if (role == 'user' || role == 'system') {
      out.write('<|im_start|>$role\n$content<|im_end|>\n');
    } else if (role == 'assistant') {
      out.write('<|im_start|>assistant\n$content');
      final calls = m['tool_calls'];
      if (calls is List && calls.isNotEmpty) {
        for (var c = 0; c < calls.length; c++) {
          if (c > 0 || content.isNotEmpty) out.write('\n');
          var call = (calls[c] as Map).cast<String, Object?>();
          if (call['function'] case final Map function
              when function.isNotEmpty) {
            call = function.cast<String, Object?>();
          }
          final arguments = call['arguments'];
          out.write(
            '<tool_call>\n{"name": "${call['name']}", "arguments": '
            '${arguments is String ? arguments : pyJsonDumps(arguments)}}'
            '\n</tool_call>',
          );
        }
      }
      out.write('<|im_end|>\n');
    } else if (role == 'tool') {
      if (i == 0 || messages[i - 1]['role'] != 'tool') {
        out.write('<|im_start|>user');
      }
      out.write('\n<tool_response>\n$content\n</tool_response>');
      if (i == messages.length - 1 || messages[i + 1]['role'] != 'tool') {
        out.write('<|im_end|>\n');
      }
    }
  }
  if (addGenerationPrompt) {
    out.write('<|im_start|>assistant\n');
  }
  return out.toString();
}

final RegExp _toolCall = RegExp(
  r'<tool_call>\s*(.*?)\s*</tool_call>\s*',
  dotAll: true,
);

/// Parses a Qwen2 / Qwen2.5 assistant reply, stripping end-of-turn markers
/// and extracting `<tool_call>` blocks.
AssistantReply parseQwen2Reply(String text) {
  var rest = text;
  for (final end in const ['<|im_end|>', '<|endoftext|>']) {
    final at = rest.indexOf(end);
    if (at >= 0) rest = rest.substring(0, at);
  }
  final calls = <ToolCall>[];
  final content = rest.replaceAllMapped(_toolCall, (m) {
    final call = _jsonCall(m[1]!);
    if (call == null) return m[0]!;
    calls.add(call);
    return '';
  });
  return AssistantReply(null, content.trim(), calls);
}

ToolCall? _jsonCall(String body) {
  Object? decoded;
  try {
    decoded = jsonDecode(body);
  } on FormatException {
    return null;
  }
  if (decoded case {'name': final String name}) {
    var arguments = decoded['arguments'] ?? const <String, Object?>{};
    if (arguments is String) {
      try {
        arguments = jsonDecode(arguments);
      } on FormatException {
        return null;
      }
    }
    if (arguments is! Map) return null;
    return ToolCall(name, {
      for (final MapEntry(:key, :value) in arguments.entries)
        '$key': value is String ? value : pyJsonDumps(value),
    });
  }
  return null;
}
