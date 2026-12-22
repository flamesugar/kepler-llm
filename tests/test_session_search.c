// test_session_search — read-only journal search, paging and session tools.
// No model or TTY: pure filesystem + local tool dispatch.
#define _POSIX_C_SOURCE 200809L

#include "agent_tools.h"
#include "session_log.h"
#include "session_search.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int failures = 0;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static int has(const char *hay, const char *needle) {
    return hay && strstr(hay, needle) != NULL;
}

static void jline(FILE *f, const char *role, const char *text, long long ts) {
    fputs("{\"role\":\"", f);
    slog_json_escape(f, role);
    fputs("\",\"content\":\"", f);
    slog_json_escape(f, text);
    fprintf(f, "\",\"ts\":%lld}\n", ts);
}

static char *slurp(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = 0;
    if (len_out) *len_out = got;
    return buf;
}

static int hit_has(const SessionSearchHit *hits, int n, const char *id,
                   int record, const char *role) {
    for (int i = 0; i < n; i++) {
        if (!strcmp(hits[i].session_id, id) && hits[i].record == record &&
            (!role || !strcmp(hits[i].role, role)))
            return 1;
    }
    return 0;
}

static void write_fixtures(const char *dir, char *pa, char *pb, char *pc,
                           size_t cap) {
    snprintf(pa, cap, "%s/chat-20261220-100000-1.jsonl", dir);
    snprintf(pb, cap, "%s/chat-20261221-120000-2.jsonl", dir);
    snprintf(pc, cap, "%s/chat-20261222-130000-3.jsonl", dir);

    FILE *f = fopen(pa, "w");
    if (f) {
        jline(f, "user", "Привет! Как настроить погоду в Москве?", 1000);
        jline(f, "assistant",
              "Для погоды в Москве нужен API и очередь задач.", 1010);
        jline(f, "tool", "{\"temp\": -5, \"text\": \"холодно\"}", 1020);
        jline(f, "user", "Расскажи про кошек", 1030);
        jline(f, "assistant",
              "Кошки любят спать; кошка спит 16 часов. \"quoted\" line\n"
              "и ещё длинный текст про погоду, чтобы проверить сниппет.",
              1040);
        fclose(f);
    }
    f = fopen(pb, "w");
    if (f) {
        jline(f, "user", "Погода завтра?", 2000);
        jline(f, "assistant", "Завтра солнечно, температура плюс пять.", 2010);
        jline(f, "user", "Настройки сессии", 2020);
        fclose(f);
    }
    f = fopen(pc, "w");
    if (f) {
        jline(f, "user", "torn journal complete record", 3000);
        fputs("{\"role\":\"assistant\",\"content\":\"torn", f);
        fclose(f);
    }
}

static void test_search(const char *dir, const char *pa, const char *pb,
                        const char *pc) {
    SessionSearchHit *hits = NULL;
    int n = 0;
    char *err = NULL;

    SessionSearchQuery q;
    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.scope = "all";
    q.dir = dir;
    q.limit = 20;
    int rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 4 && hit_has(hits, n, "chat-20261220-100000-1", 0, "user") &&
          hit_has(hits, n, "chat-20261220-100000-1", 1, "assistant") &&
          hit_has(hits, n, "chat-20261220-100000-1", 4, "assistant") &&
          hit_has(hits, n, "chat-20261221-120000-2", 0, "user"),
          "all-scope search finds matching records across journals");
    int snippets_ok = n > 0;
    for (int i = 0; i < n; i++) {
        if (!hits[i].snippet || !*hits[i].snippet || hits[i].score <= 0.0)
            snippets_ok = 0;
    }
    check(snippets_ok, "hits carry positive scores and snippets");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "ПОГОД";
    q.scope = "all";
    q.dir = dir;
    q.limit = 20;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 4, "uppercase query and prefix matching fold case");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.scope = "all";
    q.dir = dir;
    q.role = "assistant";
    q.limit = 20;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 2 && hit_has(hits, n, "chat-20261220-100000-1", 1, "assistant") &&
          hit_has(hits, n, "chat-20261220-100000-1", 4, "assistant"),
          "role filter limits hits to one role");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.session = "chat-20261221-120000-2";
    q.dir = dir;
    q.limit = 20;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 1 && hits[0].record == 0 &&
          hits[0].ts == 2000 && hits[0].session_path &&
          !strcmp(hits[0].session_path, pb),
          "session filter searches one journal and reports its path");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.current = pa;
    q.dir = dir;
    q.limit = 20;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 3 && hit_has(hits, n, "chat-20261220-100000-1", 0, "user"),
          "default scope searches the current journal");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.scope = "all";
    q.dir = dir;
    q.since = 1500;
    q.until = 2005;
    q.limit = 20;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 1 && hits[0].ts == 2000 &&
          !strcmp(hits[0].session_id, "chat-20261221-120000-2"),
          "since/until filter records by timestamp");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.scope = "all";
    q.dir = dir;
    q.limit = 2;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 2 && hits[0].ts == 3000 && hits[1].ts == 2020,
          "empty query lists newest records within limit");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "torn";
    q.scope = "all";
    q.dir = dir;
    q.limit = 5;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 1 && hits[0].record == 0 &&
          hits[0].session_path && !strcmp(hits[0].session_path, pc),
          "scan reads the complete line and ignores a torn tail");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    // Snippet collapses newlines and keeps the matching window valid.
    memset(&q, 0, sizeof q);
    q.query = "сниппет";
    q.scope = "all";
    q.dir = dir;
    q.snippet_chars = 80;
    q.limit = 5;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 1 && has(hits[0].snippet, "сниппет") &&
          !strchr(hits[0].snippet, '\n') &&
          strlen(hits[0].snippet) <= 87,
          "snippet contains the match, flattens whitespace and is bounded");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    // Snippets also center on inflected forms that match by stem.
    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.scope = "all";
    q.dir = dir;
    q.role = "assistant";
    q.snippet_chars = 40;
    q.limit = 10;
    rc = session_search_run(&q, &hits, &n, &err);
    int inflected = 0;
    for (int i = 0; i < n; i++)
        if (hit_has(hits, n, "chat-20261220-100000-1", 4, "assistant") &&
            has(hits[i].snippet, "погоду"))
            inflected = 1;
    check(rc == 0 && inflected,
          "snippet centers on an inflected stem match");
    session_search_hits_free(hits, n);
    hits = NULL;
    free(err);
    err = NULL;

    // Invalid queries fail cleanly and free their error text.
    memset(&q, 0, sizeof q);
    q.query = "... !!!";
    q.current = pa;
    q.dir = dir;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == -1 && hits == NULL && n == 0 && has(err, "no searchable"),
          "query without searchable words is rejected");
    free(err);
    err = NULL;

    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.scope = "galaxy";
    q.dir = dir;
    rc = session_search_run(&q, &hits, &n, &err);
    check(rc == -1 && has(err, "scope"), "invalid scope is rejected");
    free(err);

    // Read-only: search and read leave complete and torn files byte-identical.
    size_t lena = 0, lenc = 0;
    char *before_a = slurp(pa, &lena);
    char *before_c = slurp(pc, &lenc);
    memset(&q, 0, sizeof q);
    q.query = "погода";
    q.scope = "all";
    q.dir = dir;
    q.limit = 20;
    if (session_search_run(&q, &hits, &n, &err) == 0)
        session_search_hits_free(hits, n);
    free(err);
    err = NULL;
    hits = NULL;
    SessionRecord *recs = NULL;
    int nr = 0, total = 0;
    int rrc = session_read_records("chat-20261220-100000-1", NULL, dir, -1, 0,
                                   50, &recs, &nr, &total, &err);
    session_read_records_free(recs, nr);
    recs = NULL;
    nr = 0;
    if (rrc == 0)
        rrc = session_read_records("chat-20261222-130000-3", NULL, dir, -1, 0,
                                   50, &recs, &nr, &total, &err);
    check(rrc == 0 && nr == 1,
          "read-only scan ignores the torn tail too");
    session_read_records_free(recs, nr);
    free(err);
    err = NULL;
    recs = NULL;
    nr = 0;
    if (rrc == 0)
        rrc = session_read_records(pa, NULL, dir, -1, 4, 1, &recs, &nr,
                                   &total, &err);
    check(rrc == 0 && nr == 1 && recs[0].record == 4 && total == 5,
          "read by explicit journal path works");
    session_read_records_free(recs, nr);
    recs = NULL;
    nr = 0;
    if (rrc == 0)
        rrc = session_read_records("chat-20261221-120000-2", NULL, dir, -1,
                                   1, 1, &recs, &nr, &total, &err);
    check(rrc == 0 && nr == 1 && recs[0].record == 1 && total == 3 &&
          !strcmp(recs[0].text, "Завтра солнечно, температура плюс пять."),
          "paged read returns role, timestamp and full text");
    session_read_records_free(recs, nr);
    free(err);
    err = NULL;
    recs = NULL;
    nr = 0;
    rrc = session_read_records("chat-20261221-120000-2", NULL, dir, 2, 0, 1,
                               &recs, &nr, &total, &err);
    check(rrc == 0 && nr == 1 && recs[0].record == 2 &&
          !strcmp(recs[0].text, "Настройки сессии") && recs[0].ts == 2020,
          "exact record read uses the 0-based record number");
    session_read_records_free(recs, nr);
    recs = NULL;
    nr = 0;
    rrc = session_read_records("chat-20261221-120000-2", NULL, dir, 99, 0, 1,
                               &recs, &nr, &total, &err);
    check(rrc == 0 && nr == 0 && total == 3,
          "missing exact record is empty, not an error");
    session_read_records_free(recs, nr);
    recs = NULL;
    nr = 0;
    rrc = session_read_records("no-such-session", NULL, dir, -1, 0, 10,
                               &recs, &nr, &total, &err);
    check(rrc == -1 && has(err, "not found"),
          "missing session id is rejected");
    free(err);

    size_t lena2 = 0, lenc2 = 0;
    char *after_a = slurp(pa, &lena2);
    char *after_c = slurp(pc, &lenc2);
    check(before_a && after_a && lena == lena2 &&
          memcmp(before_a, after_a, lena) == 0 &&
          before_c && after_c && lenc == lenc2 &&
          memcmp(before_c, after_c, lenc) == 0,
          "search/read never modify journal bytes (torn tail intact)");
    free(before_a);
    free(after_a);
    free(before_c);
    free(after_c);
}

static void test_tools(const char *dir, const char *pa, const char *pb) {
    char *out = NULL;
    char *old = getenv("KLLM_CHAT_LOG_DIR");
    char oldbuf[1024];
    oldbuf[0] = 0;
    if (old) snprintf(oldbuf, sizeof oldbuf, "%s", old);
    setenv("KLLM_CHAT_LOG_DIR", dir, 1);

    agent_tools_set_journal(pa);
    int rc = agent_tool_run("session_search", "{\"query\":\"погода\",\"limit\":5}",
                            &out);
    check(rc == 0 && has(out, "session=chat-20261220-100000-1") &&
          has(out, "record=0") && has(out, "role=user") &&
          has(out, "погоду") && has(out, "ts=1000"),
          "session_search tool searches current journal with reference fields");
    free(out);
    out = NULL;

    rc = agent_tool_run("session_search",
                        "{\"query\":\"погода\",\"scope\":\"all\",\"limit\":10}",
                        &out);
    check(rc == 0 && has(out, "chat-20261220-100000-1") &&
          has(out, "chat-20261221-120000-2"),
          "session_search tool scope=all spans journals");
    free(out);
    out = NULL;

    rc = agent_tool_run("session_read",
                        "{\"session\":\"chat-20261221-120000-2\",\"record\":1}",
                        &out);
    check(rc == 0 && has(out, "record=1") &&
          has(out, "Завтра солнечно, температура плюс пять.") &&
          has(out, "total=3"),
          "session_read tool returns a full record");
    free(out);
    out = NULL;

    rc = agent_tool_run("session_read", "{\"record\":4}", &out);
    check(rc == 0 && has(out, "record=4") &&
          has(out, "длинный текст про погоду"),
          "session_read tool defaults to current journal");
    free(out);
    out = NULL;

    rc = agent_tool_run("session_search", "{\"limit\":0}", &out);
    check(rc == -1 && has(out, "limit"), "session_search rejects bad limit");
    free(out);
    out = NULL;

    agent_tools_set_journal(pb);
    rc = agent_tool_run("session_search", "{\"query\":\"настройки\"}", &out);
    check(rc == 0 && has(out, "chat-20261221-120000-2") &&
          !has(out, "chat-20261220-100000-1"),
          "set_journal switches the default session searched");
    free(out);
    out = NULL;
    agent_tools_set_journal(NULL);

    AgentToolSet plan = agent_tools(1);
    int have_search = 0, have_read = 0;
    for (int i = 0; i < plan.n; i++) {
        if (!strcmp(plan.v[i].name, "session_search")) have_search = 1;
        if (!strcmp(plan.v[i].name, "session_read")) have_read = 1;
    }
    check(have_search && have_read, "plan mode exposes session search/read");
    check(!agent_tool_needs_approval("session_search") &&
          !agent_tool_needs_approval("session_read"),
          "session tools never need approval");
    char *sum = agent_tool_summary("session_search", "{\"query\":\"погода\"}");
    check(has(sum, "session_search") && has(sum, "погода"),
          "tool summary names the session query");
    free(sum);

    if (oldbuf[0]) setenv("KLLM_CHAT_LOG_DIR", oldbuf, 1);
    else unsetenv("KLLM_CHAT_LOG_DIR");
}

static void test_scan_api(const char *pa) {
    SessionSearchHit *hits = NULL;
    int n = 0;
    char *err = NULL;
    SessionSearchQuery q;
    memset(&q, 0, sizeof q);
    q.query = "кошек";
    q.current = pa;
    q.limit = 1;
    int rc = session_search_run(&q, &hits, &n, &err);
    check(rc == 0 && n == 1 && hits[0].record == 3,
          "search result carries the exact record index");
    session_search_hits_free(hits, n);
    free(err);
    (void)rc;
}

int main(void) {
    char td[] = "/tmp/kllm-ssearch-XXXXXX";
    if (!mkdtemp(td)) { perror("mkdtemp"); return 1; }
    char pa[512], pb[512], pc[512];
    write_fixtures(td, pa, pb, pc, sizeof pa);
    test_search(td, pa, pb, pc);
    test_tools(td, pa, pb);
    test_scan_api(pa);
    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", td);
    if (system(cmd) != 0) { /* best effort */ }
    printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
