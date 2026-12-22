// test_chat — rendering of the Qwen ChatML prompt with tools, and parsing of
// <tool_call> blocks back into JSON arguments. CPU only: no model or GPU.
#define _GNU_SOURCE
#include "chat.h"
#include "agent_tools.h"
#include "think.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static int contains(const char *hay, const char *needle) {
    return hay && strstr(hay, needle) != NULL;
}

static int count_of(const char *hay, const char *needle) {
    int n = 0;
    if (!hay) return 0;
    for (const char *p = hay; (p = strstr(p, needle)); p += strlen(needle)) n++;
    return n;
}

static char *read_input(const char *s) {
    FILE *f = fmemopen((void *)s, strlen(s), "r");
    if (!f) return NULL;
    char *r = chat_read_message(f);
    fclose(f);
    return r;
}

static void test_read_message(void) {
    char *m;

    m = read_input("hello\n");
    check(m && !strcmp(m, "hello"), "read: plain line");
    free(m);

    m = read_input("one\\\ntwo\n");
    check(m && !strcmp(m, "one\ntwo"), "read: backslash continuation");
    free(m);

    m = read_input("\n");
    check(m && !m[0], "read: empty line");
    free(m);

    // A bracketed paste keeps every internal newline and is submitted by the
    // Enter after the end marker, not by the newlines inside the block.
    m = read_input("\x1b[200~one\ntwo\n\x1b[201~\n");
    check(m && !strcmp(m, "one\ntwo"), "read: paste with trailing newline");
    free(m);

    m = read_input("\x1b[200~one\ntwo\x1b[201~\n");
    check(m && !strcmp(m, "one\ntwo"), "read: paste without trailing newline");
    free(m);

    m = read_input("say \x1b[200~one\ntwo\x1b[201~\n");
    check(m && !strcmp(m, "say one\ntwo"), "read: typed prefix before paste");
    free(m);

    m = read_input("\x1b[200~a\r\nb\r\n\x1b[201~\n");
    check(m && !strcmp(m, "a\nb"), "read: paste CRLF becomes LF");
    free(m);

    const char *two_msgs = "\x1b[200~a\nb\x1b[201~\nnext\n";
    FILE *f = fmemopen((void *)two_msgs, strlen(two_msgs), "r");
    char *first = f ? chat_read_message(f) : NULL;
    char *second = f ? chat_read_message(f) : NULL;
    if (f) fclose(f);
    check(first && !strcmp(first, "a\nb") && second && !strcmp(second, "next"),
          "read: message after paste");
    free(first); free(second);
}

static void test_params(void) {    char *out = NULL;
    check(chat_render_tool_call(&out, "bash", "{\"command\":\"ls -la\",\"timeout\":5}") == 0,
          "render_tool_call: returns 0");
    check(contains(out, "<tool_call>\n<function=bash>\n"), "render_tool_call: opens block");
    check(contains(out, "<parameter=command>\nls -la\n</parameter>"), "render_tool_call: string param");
    check(contains(out, "<parameter=timeout>\n5\n</parameter>"), "render_tool_call: number param");
    check(contains(out, "</function>\n</tool_call>"), "render_tool_call: closes block");
    free(out);

    out = NULL;
    check(chat_render_tool_call(&out, "read", "{\"path\":\"a\\\"b.py\"}") == 0 &&
                  contains(out, "<parameter=path>\na\"b.py\n</parameter>"),
          "render_tool_call: unescapes quotes");
    free(out);

    out = NULL;
    check(chat_render_tool_call(&out, "x", "{\"n\":{\"deep\":[1,2]}}") == 0 &&
                  contains(out, "<parameter=n>\n{\"deep\":[1,2]}\n</parameter>"),
          "render_tool_call: nested JSON stays JSON");
    free(out);
}

static void test_parse(void) {
    ChatToolCalls tc;
    char *clean = NULL;
    const char *gen =
        "I will check the file.\n"
        "<tool_call>\n<function=read>\n<parameter=path>\nbug.py\n</parameter>\n</function>\n</tool_call>";
    check(chat_parse_tool_calls(gen, &tc, &clean) == 0, "parse: returns 0");
    check(tc.n == 1, "parse: one call");
    check(tc.n == 1 && !strcmp(tc.v[0].name, "read"), "parse: name");
    check(tc.n == 1 && !strcmp(tc.v[0].args, "{\"path\":\"bug.py\"}"), "parse: args JSON");
    check(clean && !strcmp(clean, "I will check the file."), "parse: clean text");
    chat_tool_calls_free(&tc);
    free(clean);

    const char *two =
        "<tool_call>\n<function=bash>\n<parameter=command>\npython3 bug.py\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=edit>\n<parameter=path>\nbug.py\n</parameter>\n<parameter=old>\na - b\n</parameter>\n"
        "<parameter=new>\na + b\n</parameter>\n</function>\n</tool_call>";
    check(chat_parse_tool_calls(two, &tc, &clean) == 0 && tc.n == 2, "parse: two blocks");
    check(tc.n == 2 && !strcmp(tc.v[1].name, "edit"), "parse: second name");
    check(tc.n == 2 && contains(tc.v[1].args, "\"old\":\"a - b\""), "parse: second args");
    chat_tool_calls_free(&tc);
    free(clean);

    check(chat_parse_tool_calls("No tools needed here.", &tc, &clean) == 0 && tc.n == 0 &&
                  clean && !strcmp(clean, "No tools needed here."),
          "parse: plain answer passthrough");
    chat_tool_calls_free(&tc);
    free(clean);

    check(chat_parse_tool_calls("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n"
                                "</function>\n</tool_call>",
                                &tc, &clean) == 0 &&
                  tc.n == 1 && !strcmp(tc.v[0].args, "{\"command\":\"ls\"}") && clean && !*clean,
          "parse: call only, empty clean text");
    chat_tool_calls_free(&tc);
    free(clean);
}

static void test_prompt(void) {
    ChatTool tools[2] = {
        {"read", "Read a file", "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}"},
        {"bash", "Run a command", "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}"},
    };
    ChatMsg msgs[5] = {
        {"system", "You fix code."},
        {"user", "Fix bug.py. prints 42"},
        {"assistant", "I read it.\n<tool_call>\n<function=read>\n<parameter=path>\nbug.py\n</parameter>\n</function>\n</tool_call>"},
        {"tool", "return a - b"},
        {"user", ""},
    };
    char buf[8192];
    int n = chat_prompt(msgs, 4, tools, 2, CHAT_MODE_QWEN, 0, buf, sizeof buf);
    check(n > 0, "prompt: renders");
    check(contains(buf, "<|im_start|>system\n# Tools\n"), "prompt: tool block first");
    check(contains(buf, "<tools>\nread(path): Read a file\nbash(command): Run a command\n</tools>"),
          "prompt: compact tool signatures");
    check(!contains(buf, "\"type\":\"function\""), "prompt: no JSON schemas in the Qwen prompt");
    check(contains(buf, "</tools>\nCall tools only in this exact format, with all required "
                        "parameters and nothing after the call:\n"
                        "<tool_call>\n<function=NAME>\n<parameter=KEY>\nvalue\n"
                        "</parameter>\n</function>\n</tool_call>\n"
                        "If no tool is needed, answer normally without mentioning tools."),
          "prompt: compact call format reminder");
    check(!contains(buf, "</IMPORTANT>"), "prompt: old long reminder is gone");
    check(contains(buf, "\n\nYou fix code.<|im_end|>\n"), "prompt: system merged after tools");
    check(count_of(buf, "<|im_start|>system") == 1, "prompt: one system turn");
    check(contains(buf, "<|im_start|>assistant\n" THINK_OPEN "\n\n" THINK_CLOSE "\n\nI read it.\n"
                        "<tool_call>\n<function=read>"),
          "prompt: assistant call replayed after closed think");
    check(contains(buf, "<|im_start|>user\n<tool_response>\nreturn a - b\n</tool_response><|im_end|>\n"),
          "prompt: tool result as user turn");
    {
        const char *gen = "<|im_start|>assistant\n" THINK_OPEN "\n\n" THINK_CLOSE "\n\n";
        check(n > 0 && n >= (int)strlen(gen) && !strcmp(buf + n - strlen(gen), gen),
              "prompt: generation prompt closes thinking");
    }

    // No tools, no system: plain ChatML, thinking left open when asked.
    ChatMsg one[1] = {{"user", "Hi"}};
    n = chat_prompt(one, 1, NULL, 0, CHAT_MODE_QWEN, 1, buf, sizeof buf);
    {
        const char *want = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" THINK_OPEN "\n";
        check(n > 0 && !strcmp(buf, want), "prompt: plain open-thinking form");
    }

    // Two tool results in a row share one user turn.
    ChatMsg multi[3] = {{"tool", "a"}, {"tool", "b"}, {"user", "next"}};
    n = chat_prompt(multi, 3, NULL, 0, CHAT_MODE_QWEN, 0, buf, sizeof buf);
    check(count_of(buf, "<|im_start|>user") == 2, "prompt: consecutive tool results share a turn");
    check(contains(buf, "<tool_response>\na\n</tool_response>\n<tool_response>\nb\n</tool_response><|im_end|>"),
          "prompt: two responses joined");
    {
        // Qwen tool results need no Gemma call names; NULL names must work.
        ChatMsg one_tool[1] = {{"tool", "smoke-ok"}};
        int tn = chat_prompt_tool_results(one_tool, 1, NULL, 0, CHAT_MODE_QWEN,
                                          buf, sizeof buf);
        check(tn > 0 && contains(buf, "<tool_response>\nsmoke-ok\n</tool_response>"),
              "prompt: qwen tool results accept no call names");
    }

    // Dialect detection: the model's own render decides.
    check(chat_detect_mode(buf) == CHAT_MODE_QWEN, "detect: chatml is qwen");
    {
        ChatMsg g4[3] = {
            {"system", "You answer in one word."},
            {"user", "Capital of France?"},
            {"assistant", "Paris"},
        };
        int gn = chat_prompt_mode(g4, 2, NULL, 0, CHAT_MODE_GEMMA4, 0, buf, sizeof buf);
        check(gn > 0, "gemma4 prompt: renders");
        check(contains(buf, "<bos><|turn>system\nYou answer in one word.<turn|>\n"),
              "gemma4 prompt: system turn");
        check(contains(buf, "<|turn>user\nCapital of France?<turn|>\n<|turn>model\n"),
              "gemma4 prompt: user turn and model header");
        check(count_of(buf, "<bos>") == 1, "gemma4 prompt: one bos");
        check(chat_detect_mode(buf) == CHAT_MODE_GEMMA4, "detect: turn tags are gemma4");
        check(chat_mode_parse("gemma4") == CHAT_MODE_GEMMA4, "mode: gemma4 name");
        check(chat_mode_name(CHAT_MODE_GEMMA4) != NULL &&
              !strcmp(chat_mode_name(CHAT_MODE_GEMMA4), "gemma4"), "mode: gemma4 label");
    }
    {
        ChatTool gt = {
            "read", "Read a file",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\","
            "\"description\":\"Path\"}},\"required\":[\"path\"]}"};
        ChatMsg gm[2] = {
            {"user", "Read bug.py"},
            {"assistant", "<|tool_call>call:read{path:<|\"|>bug.py<|\"|>}<tool_call|>"},
        };
        int gn = chat_prompt_mode(gm, 1, &gt, 1, CHAT_MODE_GEMMA4, 0, buf, sizeof buf);
        check(gn > 0, "gemma4 tools: prompt renders");
        check(contains(buf, "<|tool>declaration:read{description:<|\"|>Read a file<|\"|>,parameters:{"),
              "gemma4 tools: declaration");
        check(contains(buf, "type:<|\"|>STRING<|\"|>") &&
              contains(buf, "required:[<|\"|>path<|\"|>]"),
              "gemma4 tools: schema translated");

        // The call DSL comes back as JSON arguments.
        ChatToolCalls tc; char *clean = NULL;
        const char *txt = "I'll read it.\n<|tool_call>call:read{path:<|\"|>bug.py<|\"|>,"
                          "n:3,deep:{x:[true,null]},note:raw text}<tool_call|>";
        check(chat_parse_calls_mode(txt, CHAT_MODE_GEMMA4, &tc, &clean) == 0 &&
              tc.n == 1 && !strcmp(tc.v[0].name, "read"),
              "gemma4 tools: call parses");
        check(tc.n == 1 &&
              !strcmp(tc.v[0].args,
                      "{\"path\":\"bug.py\",\"n\":3,\"deep\":{\"x\":[true,null]},\"note\":\"raw text\"}"),
              "gemma4 tools: arguments are JSON");
        check(clean && !strcmp(clean, "I'll read it."), "gemma4 tools: clean text");
        chat_tool_calls_free(&tc);
        free(clean);

        // Results continue the model turn and carry the call names.
        ChatMsg tr[3] = {
            {"user", "Read bug.py"},
            {"assistant", "<|tool_call>call:read{path:<|\"|>bug.py<|\"|>}<tool_call|>"},
            {"tool", "line1\nline2"},
        };
        gn = chat_prompt_mode(tr, 3, NULL, 0, CHAT_MODE_GEMMA4, 0, buf, sizeof buf);
        check(gn > 0 && contains(buf, "<|tool_response>response:read{value:<|\"|>line1\nline2<|\"|>}"
                                      "<tool_response|>"),
              "gemma4 tools: response block named");
        check(!contains(buf, "<tool_call|><turn|>"), "gemma4 tools: model turn stays open");
        check(gn > 16 && !strcmp(buf + gn - 16, "<tool_response|>"),
              "gemma4 tools: no new model header after results");
    }
    check(chat_detect_mode("<|start_header_id|>user<|end_header_id|>\n") == CHAT_MODE_GENERIC,
          "detect: llama headers are generic");
    check(chat_detect_mode("plain text") == CHAT_MODE_GENERIC, "detect: no markers is generic");
    check(chat_detect_mode(NULL) == CHAT_MODE_GENERIC, "detect: NULL is generic");

    // OpenAI-style JSON tool call: the standard `"name":` form must parse.
    {
        ChatToolCalls tc; char *clean = NULL;
        const char *txt = "Before {\"name\":\"read_file\",\"arguments\":{\"path\":\"x\"}} after";
        chat_parse_calls_mode(txt, CHAT_MODE_JSON, &tc, &clean);
        check(tc.n == 1 && !strcmp(tc.v[0].name, "read_file") &&
              !strcmp(tc.v[0].args, "{\"path\":\"x\"}"),
              "parse: JSON tool call");
        check(clean && strstr(clean, "Before") && strstr(clean, "after"),
              "parse: JSON tool call clean text");
        chat_tool_calls_free(&tc); free(clean);
    }

    // Blank lines around the tags (the model writes them) and a call with no
    // closing tag yet (cut off by the limit) must still parse.
    {
        ChatToolCalls tc; char *clean = NULL;
        const char *txt = "<tool_call>\n\n<function=read_file>\n\n<parameter=path>\n\nbug.py\n\n"
                          "</parameter>\n\n</function>\n\n</tool_call>\n\n";
        chat_parse_calls_mode(txt, CHAT_MODE_QWEN, &tc, &clean);
        check(tc.n == 1 && !strcmp(tc.v[0].name, "read_file") && !strcmp(tc.v[0].args, "{\"path\":\"bug.py\"}"),
              "parse: blank lines around tags");
        chat_tool_calls_free(&tc); free(clean); clean = NULL;
        const char *cut = "<tool_call>\n\n<function=read_file>\n\n<parameter=path>\n\nbug.py";
        chat_parse_calls_mode(cut, CHAT_MODE_QWEN, &tc, &clean);
        check(tc.n == 0, "parse: cut-off block yields no call");
        chat_tool_calls_free(&tc); free(clean);
    }

    // Overflow is reported, not truncated.
    check(chat_prompt(one, 1, NULL, 0, CHAT_MODE_QWEN, 0, buf, 8) == -1, "prompt: overflow returns -1");
}

static void test_compact_agent_prompt(void) {
    // Optional parameter types, nested schema objects and empty specs all
    // collapse to one readable line per tool.
    ChatTool one = {
        "demo", "Demo tool.",
        "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"x\"},"
        "\"n\":{\"type\":\"integer\"},\"ok\":{\"type\":\"boolean\"},"
        "\"xs\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"name\"]}"
    };
    ChatTool bare = { "bare", "No args.", "" };
    ChatMsg m[2] = {{"system", "S"}, {"user", "hi"}};
    char buf[8192];
    int n = chat_prompt(m, 2, &one, 1, CHAT_MODE_QWEN, 0, buf, sizeof buf);
    check(n > 0 && contains(buf, "<tools>\ndemo(name,n?:int,ok?:bool,xs?:list): Demo tool.\n</tools>"),
          "compact: optional types and nested arrays");
    n = chat_prompt(m, 2, &bare, 1, CHAT_MODE_QWEN, 0, buf, sizeof buf);
    check(n > 0 && contains(buf, "<tools>\nbare(): No args.\n</tools>"),
          "compact: missing schema renders empty signature");

    // The whole agent mode prompt is English and stays well under the ~4k
    // context budget, leaving room for history and the answer.
    AgentToolSet a = agent_tools(0);
    AgentToolSet p = agent_tools(1);
    char *big = malloc(32768);
    int an = big ? chat_prompt(m, 2, a.v, a.n, CHAT_MODE_QWEN, 0, big, 32768) : -1;
    check(an > 0 && an < 8000, "agent: 42 compact tool lines stay below 8 KB");
    check(an > 0 && contains(big, "read_file(path,offset?:int,limit?:int): Read text/PDF lines (scanned pages OCR/vision).") &&
          contains(big, "queue_add(prompt,mode?,in?:int,at?:int,max_steps?:int,attempts?:int,"
                        "timeout?:int,policy?:list,allow_tools?:bool,auto?:bool,model?,ctx?:int,"
                        "npred?:int,task_id?,parent_session?):"),
          "agent: compact signatures keep all parameters");
    check(an > 0 && !contains(big, "\"description\":") &&
          !contains(big, "\"type\":\"function\""),
          "agent: no verbose JSON schema repetition");
    int pn = big ? chat_prompt(m, 2, p.v, p.n, CHAT_MODE_QWEN, 0, big, 32768) : -1;
    check(pn > 0 && pn < an, "plan: read-only subset is shorter than agent");
    free(big);
}

int main(void) {
    test_read_message();
    test_params();
    test_parse();
    test_prompt();
    test_compact_agent_prompt();
    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "all chat checks passed",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
