/// Llama 3 / 3.1 / 3.2 Instruct chat template and reply parser.
///
/// Messages and tools use the Hugging Face JSON shapes (see
/// chat_template.dart):
///
/// * starts with `<|begin_of_text|>`;
/// * each message is wrapped in
///   `<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>`;
/// * `tool` role turns render under the `ipython` header, as in Llama 3.1
///   and 3.2 Instruct;
/// * when tools are offered, their JSON function definitions are injected
///   into the system header with JSON tool-call instructions, and JSON
///   tool calls (`{"name": ..., "parameters": ...}` or `arguments`, with
///   optional `<|python_tag|>`) are parsed into [AssistantReply.toolCalls].
library;

import 'dart:convert';

import 'chat_format.dart';
import 'chat_template.dart' show pyJsonDumps;
import 'tool_calls.dart';

final class Llama3ChatFormat implements ChatFormat {
  const Llama3ChatFormat();

  @override
  String render(
    List<Map<String, Object?>> messages, {
    List<Map<String, Object?>>? tools,
    bool addGenerationPrompt = true,
    bool enableThinking = true,
  }) => renderLlama3Chat(
    messages,
    tools: tools,
    addGenerationPrompt: addGenerationPrompt,
  );

  @override
  AssistantReply parseReply(String text) => parseLlama3Reply(text);
}

/// Renders a conversation in the Llama 3 / 3.1 / 3.2 Instruct header format.
String renderLlama3Chat(
  List<Map<String, Object?>> messages, {
  List<Map<String, Object?>>? tools,
  bool addGenerationPrompt = true,
}) {
  final out = StringBuffer('<|begin_of_text|>');
  final hasTools = tools != null && tools.isNotEmpty;
  final firstIsSystem =
      messages.isNotEmpty && messages.first['role'] == 'system';
  if (firstIsSystem || hasTools) {
    out.write('<|start_header_id|>system<|end_header_id|>\n\n');
    if (firstIsSystem) {
      final content = messages.first['content'];
      if (content is String && content.isNotEmpty) {
        out.write(content.trim());
        if (hasTools) out.write('\n\n');
      }
    }
    if (hasTools) {
      out.write(
        'Given the following functions, please respond with a JSON for a '
        'function call with its proper arguments that best answers the '
        'given prompt.\n\n'
        'Respond in the format {"name": function name, "parameters": '
        'dictionary of argument name and its value}. Do not use variables.\n\n',
      );
      for (final tool in tools) {
        out.write('${pyJsonDumps(tool)}\n\n');
      }
    }
    out.write('<|eot_id|>');
  }

  for (var i = firstIsSystem ? 1 : 0; i < messages.length; i++) {
    final m = messages[i];
    final role = m['role'];
    final content = m['content'] is String
        ? (m['content'] as String).trim()
        : '';
    if (role == 'tool') {
      out.write(
        '<|start_header_id|>ipython<|end_header_id|>\n\n$content<|eot_id|>',
      );
    } else if (role == 'assistant') {
      out.write('<|start_header_id|>assistant<|end_header_id|>\n\n');
      final calls = m['tool_calls'];
      if (calls is List && calls.isNotEmpty) {
        for (var c = 0; c < calls.length; c++) {
          if (c > 0) out.write('\n');
          var call = (calls[c] as Map).cast<String, Object?>();
          if (call['function'] case final Map function
              when function.isNotEmpty) {
            call = function.cast<String, Object?>();
          }
          final arguments = call['arguments'] ?? call['parameters'];
          out.write(
            '{"name": "${call['name']}", "parameters": '
            '${arguments is String ? arguments : pyJsonDumps(arguments)}}',
          );
        }
        if (content.isNotEmpty) out.write('\n$content');
      } else {
        out.write(content);
      }
      out.write('<|eot_id|>');
    } else {
      out.write(
        '<|start_header_id|>$role<|end_header_id|>\n\n$content<|eot_id|>',
      );
    }
  }

  if (addGenerationPrompt) {
    out.write('<|start_header_id|>assistant<|end_header_id|>\n\n');
  }
  return out.toString();
}

/// Parses a Llama 3 / 3.1 / 3.2 Instruct reply, stripping end-of-turn markers
/// and extracting JSON tool calls when present.
AssistantReply parseLlama3Reply(String text) {
  var rest = text;
  for (final end in const ['<|eot_id|>', '<|eom_id|>', '<|end_of_text|>']) {
    final at = rest.indexOf(end);
    if (at >= 0) rest = rest.substring(0, at);
  }
  var trimmed = rest.trim();
  if (trimmed.startsWith('<|python_tag|>')) {
    trimmed = trimmed.substring('<|python_tag|>'.length).trim();
  }
  final call = _tryParseJsonCall(trimmed);
  if (call != null) {
    return AssistantReply(null, '', [call]);
  }
  return AssistantReply(null, trimmed, const []);
}

ToolCall? _tryParseJsonCall(String body) {
  if (!body.startsWith('{') || !body.endsWith('}')) return null;
  Object? decoded;
  try {
    decoded = jsonDecode(body);
  } on FormatException {
    return null;
  }
  if (decoded case {'name': final String name}) {
    var args =
        decoded['parameters'] ??
        decoded['arguments'] ??
        const <String, Object?>{};
    if (args is String) {
      try {
        args = jsonDecode(args);
      } on FormatException {
        return null;
      }
    }
    if (args is! Map) return null;
    return ToolCall(name, {
      for (final MapEntry(:key, :value) in args.entries)
        '$key': value is String ? value : pyJsonDumps(value),
    });
  }
  return null;
}
