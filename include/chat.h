#ifndef KLLM_CHAT_H
#define KLLM_CHAT_H
#include <stddef.h>
#include <stdio.h>
#include "runtime.h"

// Chat rendering for the model's own ChatML dialect: tools go into a template
// system block, a call is written as <tool_call><function=...> with
// <parameter=...> values, and tool results come back as user turns holding
// <tool_response>. Qwen checkpoints are trained on exactly this, so native
// tool calling needs no grammar: parsing the generated text into OpenAI
// tool_calls is enough.
//
// Two fallbacks exist for checkpoints without that dialect:
//   generic — the same role markers, tools described as a plain list;
//   json    — no special tokens at all; the model answers a call with one
//             JSON object {"name":...,"arguments":{...}}. Small checkpoints
//             that keep drifting out of the XML format tend to hold this one.
typedef enum { CHAT_MODE_NONE, CHAT_MODE_QWEN, CHAT_MODE_GENERIC, CHAT_MODE_JSON, CHAT_MODE_GEMMA4 } ChatMode;

// One OpenAI function declaration. `spec` is the JSON Schema object, copied
// into the prompt verbatim so the model sees the shape the client sent.
typedef struct { const char *name, *description, *spec; } ChatTool;

// One call the model asked for: name + arguments as a JSON object string.
typedef struct { char *name, *args; } ChatToolCall;
typedef struct { ChatToolCall *v; int n; } ChatToolCalls;

void chat_tool_calls_free(ChatToolCalls *tc);

const char *chat_mode_name(ChatMode m);
ChatMode chat_mode_parse(const char *s);           // NULL/unknown -> NONE
// Text that ends a tool call in this mode, or NULL (json: end of object).
const char *chat_tool_call_end(ChatMode m);

// Render a conversation. Assistant turns before the latest user query lose
// their reasoning block; later ones keep an empty closed one, like the
// template. A "tool" turn becomes the user turn that follows; consecutive
// tool turns share one. `think` = 0 closes the reasoning block so the answer
// comes straight away, 1 leaves it open. Returns the prompt length, -1 when
// it does not fit or on allocation failure.
int chat_prompt_mode(const ChatMsg *msgs, int n, const ChatTool *tools, int ntools,
                     ChatMode m, int think, char *out, size_t cap);

// Pick the dialect from a model's own render of a trivial conversation: Qwen
// ChatML markers mean qwen, anything else means generic.
ChatMode chat_detect_mode(const char *rendered);

// Extract calls from generated text according to the mode. `clean` gets the
// text with every call removed and the remainder trimmed.
int chat_parse_calls_mode(const char *text, ChatMode m, ChatToolCalls *out, char **clean);

// One ChatML tool call, in the form the template replays it in history.
int chat_render_tool_call(char **out, const char *name, const char *args);

// Names of the calls in an already-rendered assistant message, in order.
// Only the Gemma 4 dialect needs them (tool results are labelled); other
// modes return an empty list.
char **chat_call_names(const char *text, ChatMode m, int *n);
void chat_call_names_free(char **names, int n);

// Tool results as a continuation of the model turn. Qwen ignores `names` and
// renders the usual user turn; Gemma 4 needs the names to label each block.
int chat_prompt_tool_results(const ChatMsg *msgs, int n, const char *const *names, int nn,
                             ChatMode m, char *out, size_t cap);

// Lower-level pieces, used by tests and by serve.
int chat_prompt(const ChatMsg *msgs, int n, const ChatTool *tools, int ntools,
                int dialect_qwen, int think, char *out, size_t cap);
int chat_parse_tool_calls(const char *text, ChatToolCalls *out, char **clean);

// Read one interactive message. Bracketed-paste blocks keep their newlines and
// are submitted only by the Enter that follows the block.
char *chat_read_message(FILE *in);

#endif
