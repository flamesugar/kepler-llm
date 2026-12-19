// agent_report.c — built-in report templates for the interactive agent.
//
// A report is described by a small structured spec (title, optional subtitle,
// summary, Markdown-lite body, author/date/to and a numbered source list) and
// rendered by one of four templates: report, brief, memo or slides. The
// template expands to Markdown-lite blocks consumed by the native document
// writers (agent_docs.c / agent_pdf.c), so HTML, DOCX, PDF, PPTX, Markdown
// and plain text share one pipeline. Sources are numbered in order and
// appended as a final section, keeping inline citations like [1] meaningful.
#include "agent_tools_internal.h"
#include "agent_docs_internal.h"
#include "kl_json.h"
#include "kl_util.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define REPORT_MAX_FIELD   512
#define REPORT_MAX_SOURCE  2048
#define REPORT_MAX_SOURCES 100
#define REPORT_MAX_BYTES   (1024 * 1024)

typedef struct {
    char **v;
    int n, cap;
} ReportSources;

static int report_err(char **err, const char *fmt, ...) {
    if (!err) return -1;
    va_list ap;
    va_start(ap, fmt);
    *err = kl_vasprintf(fmt, ap);
    va_end(ap);
    return -1;
}

static void report_sources_free(ReportSources *s) {
    for (int i = 0; i < s->n; i++) free(s->v[i]);
    free(s->v);
    memset(s, 0, sizeof *s);
}

static int has_nonspace(const char *s) {
    if (!s) return 0;
    for (; *s; s++)
        if (!isspace((unsigned char)*s)) return 1;
    return 0;
}

// Trim, collapse control characters to spaces and cap one-line fields.
// Returns 0 with *out = NULL when the input is empty/whitespace.
static int clean_line(const char *in, size_t max, const char *what,
                      char **out, char **err) {
    *out = NULL;
    if (!in) return 0;
    size_t n = strlen(in);
    char *s = malloc(n + 1);
    if (!s) return report_err(err, "ERROR: write_report: out of memory.");
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)in[i];
        s[i] = (c < 0x20 || c == 0x7f) ? ' ' : (char)c;
    }
    size_t a = 0, b = n;
    while (a < b && s[a] == ' ') a++;
    while (b > a && s[b - 1] == ' ') b--;
    if (a == b) {
        free(s);
        return 0;
    }
    if (b - a > max) {
        free(s);
        return report_err(err, "ERROR: write_report: %s is too long (limit %zu bytes).",
                          what, max);
    }
    memmove(s, s + a, b - a);
    s[b - a] = 0;
    *out = s;
    return 0;
}

static int sources_push(ReportSources *s, char *line, char **err) {
    if (s->n == s->cap) {
        int nc = s->cap ? s->cap * 2 : 8;
        char **p = realloc(s->v, (size_t)nc * sizeof *p);
        if (!p) return report_err(err, "ERROR: write_report: out of memory.");
        s->v = p;
        s->cap = nc;
    }
    s->v[s->n++] = line;
    return 0;
}

static const char *ext_of(const char *path) {
    const char *dot = strrchr(path, '.');
    const char *slash = strrchr(path, '/');
    if (!dot || (slash && dot < slash) || !dot[1]) return "";
    return dot + 1;
}

static int json_member_str(KlJsonCur obj, const char *key, int idx,
                           char **out, char **err) {
    *out = NULL;
    KlJsonCur val;
    if (!kl_json_member(obj, key, &val)) return 0;
    kl_json_ws(&val);
    if (val.p >= val.e || *val.p != '"')
        return report_err(err, "ERROR: write_report: source %d field \"%s\" must be a string.",
                          idx, key);
    KlJsonCur cur = val;
    char *s = kl_json_str(&cur);
    if (!s) return report_err(err, "ERROR: write_report: malformed source %d.", idx);
    *out = s;
    return 0;
}

static int source_from_object(KlJsonCur elem, int idx, char **line,
                              char **err) {
    char *title = NULL, *url = NULL, *note = NULL;
    char *t = NULL, *u = NULL, *n = NULL;
    char label[64];
    int rc = -1;
    if (json_member_str(elem, "title", idx, &title, err) ||
        json_member_str(elem, "url", idx, &url, err) ||
        json_member_str(elem, "note", idx, &note, err))
        goto done;
    snprintf(label, sizeof label, "source %d title", idx);
    if (clean_line(title, REPORT_MAX_SOURCE, label, &t, err)) goto done;
    snprintf(label, sizeof label, "source %d url", idx);
    if (clean_line(url, REPORT_MAX_SOURCE, label, &u, err)) goto done;
    snprintf(label, sizeof label, "source %d note", idx);
    if (clean_line(note, REPORT_MAX_SOURCE, label, &n, err)) goto done;
    KlBuf b = {0};
    if (t) kl_buf_s(&b, t);
    if (u) {
        if (b.n) kl_buf_s(&b, " \xE2\x80\x94 ");
        kl_buf_s(&b, u);
    }
    if (n) {
        if (b.n) kl_buf_s(&b, " \xE2\x80\x94 ");
        kl_buf_s(&b, n);
    }
    if (b.n == 0) {
        kl_buf_free(&b);
        report_err(err, "ERROR: write_report: source %d is empty.", idx);
        goto done;
    }
    if (b.n > REPORT_MAX_SOURCE) {
        kl_buf_free(&b);
        report_err(err, "ERROR: write_report: source %d is too long (limit %d bytes).",
                   idx, REPORT_MAX_SOURCE);
        goto done;
    }
    *line = b.p;
    rc = 0;
done:
    free(title);
    free(url);
    free(note);
    free(t);
    free(u);
    free(n);
    return rc;
}

static int source_from_string(KlJsonCur elem, int idx, char **line,
                              char **err) {
    KlJsonCur c = elem;
    kl_json_ws(&c);
    if (c.p >= c.e || *c.p != '"')
        return report_err(err, "ERROR: write_report: malformed source %d.", idx);
    char *raw = kl_json_str(&c);
    if (!raw) return report_err(err, "ERROR: write_report: malformed source %d.", idx);
    char *clean = NULL;
    if (clean_line(raw, REPORT_MAX_SOURCE, "source", &clean, err)) {
        free(raw);
        return -1;
    }
    free(raw);
    if (!clean)
        return report_err(err, "ERROR: write_report: source %d is empty.", idx);
    *line = clean;
    return 0;
}

static int parse_sources(const char *raw, ReportSources *out, char **err) {
    if (!raw) return 0;
    const char *p = raw;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) return 0;
    if (*p != '[')
        return report_err(err, "ERROR: write_report: \"sources\" must be a JSON "
                               "array of strings or {title, url, note} objects.");
    const char *end = NULL;
    if (kl_json_skip(p, p + strlen(p), &end, 0))
        return report_err(err, "ERROR: write_report: \"sources\" is not valid JSON.");
    for (const char *t = end; *t; t++)
        if (!isspace((unsigned char)*t))
            return report_err(err, "ERROR: write_report: \"sources\" is not valid JSON.");
    KlJsonCur arr = { p, p + strlen(p) };
    KlJsonCur elem;
    int idx = 0;
    for (;;) {
        int r = kl_json_arr_next(&arr, &elem);
        if (r == 0) break;
        if (r < 0)
            return report_err(err, "ERROR: write_report: \"sources\" is not valid JSON.");
        if (++idx > REPORT_MAX_SOURCES)
            return report_err(err, "ERROR: write_report: too many sources (limit %d).",
                              REPORT_MAX_SOURCES);
        kl_json_ws(&elem);
        char *line = NULL;
        if (elem.p >= elem.e) {
            report_err(err, "ERROR: write_report: source %d is empty.", idx);
            goto fail;
        }
        if (*elem.p == '"') {
            if (source_from_string(elem, idx, &line, err)) goto fail;
        } else if (*elem.p == '{') {
            if (source_from_object(elem, idx, &line, err)) goto fail;
        } else {
            report_err(err, "ERROR: write_report: source %d must be a string or an "
                            "object with title/url/note.", idx);
            goto fail;
        }
        if (sources_push(out, line, err)) {
            free(line);
            goto fail;
        }
    }
    return 0;
fail:
    report_sources_free(out);
    return -1;
}

static int ensure_gap(KlBuf *b) {
    if (b->n == 0) return 0;
    if (b->p[b->n - 1] != '\n')
        if (kl_buf_c(b, '\n')) return -1;
    if (b->n < 2 || b->p[b->n - 2] != '\n' || b->p[b->n - 1] != '\n')
        if (kl_buf_c(b, '\n')) return -1;
    return 0;
}

static int put_raw(KlBuf *b, const char *s) {
    if (!s || !*s) return 0;
    if (ensure_gap(b)) return -1;
    if (kl_buf_s(b, s)) return -1;
    if (b->p[b->n - 1] != '\n')
        if (kl_buf_c(b, '\n')) return -1;
    return 0;
}

static int put_heading(KlBuf *b, int level, const char *text) {
    if (!text || !*text) return 0;
    if (ensure_gap(b)) return -1;
    for (int i = 0; i < level; i++)
        if (kl_buf_c(b, '#')) return -1;
    if (kl_buf_c(b, ' ') || kl_buf_s(b, text) || kl_buf_c(b, '\n')) return -1;
    return 0;
}

static int put_rule(KlBuf *b) {
    if (ensure_gap(b)) return -1;
    return kl_buf_s(b, "---\n");
}

static void put_plain_inline(KlBuf *b, const char *s) {
    while (s && *s) {
        if (!strncmp(s, "**", 2)) { s += 2; continue; }
        if (*s == '`') { s++; continue; }
        kl_buf_c(b, *s++);
    }
}

// Render Markdown-lite blocks as readable plain text for `.txt` reports.
static int render_plain(const char *md, KlBuf *out) {
    DocBlocks bs = {0};
    if (agent_doc_parse_blocks(md, &bs)) return -1;
    int num = 0;
    for (int i = 0; i < bs.n; i++) {
        const DocBlk *blk = &bs.v[i];
        if (blk->kind == BLK_BULLET) {
            kl_buf_s(out, "- ");
            put_plain_inline(out, blk->text);
            kl_buf_c(out, '\n');
            num = 0;
        } else if (blk->kind == BLK_NUM) {
            char nbuf[24];
            int nn = snprintf(nbuf, sizeof nbuf, "%d. ", ++num);
            kl_buf_add(out, nbuf, (size_t)nn);
            put_plain_inline(out, blk->text);
            kl_buf_c(out, '\n');
        } else if (blk->kind == BLK_RULE) {
            kl_buf_s(out, "--------\n\n");
            num = 0;
        } else {
            put_plain_inline(out, blk->text);
            kl_buf_s(out, "\n\n");
            num = 0;
        }
    }
    agent_doc_blocks_free(&bs);
    return 0;
}

int agent_report_write(const AgentReportSpec *spec, char **out, char **err) {
    if (out) *out = NULL;
    if (!spec || !spec->path || !*spec->path)
        return report_err(err, "ERROR: write_report needs a non-empty \"path\".");

    const char *fmt = (spec->format && *spec->format) ? spec->format : ext_of(spec->path);
    if (!fmt || !*fmt)
        return report_err(err, "ERROR: write_report: cannot infer format from %s "
                               "(use .html, .docx, .pdf, .pptx, .md, .txt or "
                               "an explicit \"format\").", spec->path);
    if (!strcasecmp(fmt, "markdown")) fmt = "md";
    else if (!strcasecmp(fmt, "htm")) fmt = "html";
    int fmt_ok = !strcasecmp(fmt, "txt") || !strcasecmp(fmt, "md") ||
                 !strcasecmp(fmt, "html") || !strcasecmp(fmt, "docx") ||
                 !strcasecmp(fmt, "pdf") || !strcasecmp(fmt, "pptx");
    if (!fmt_ok)
        return report_err(err, "ERROR: write_report: unsupported report format \"%s\" "
                               "(use txt, md, html, docx, pdf or pptx; use write_doc "
                               "for xlsx/csv/json).", fmt);

    const char *tpl = (spec->template_name && *spec->template_name)
                          ? spec->template_name : "report";
    int is_report = !strcasecmp(tpl, "report");
    int is_brief = !strcasecmp(tpl, "brief");
    int is_memo = !strcasecmp(tpl, "memo");
    int is_slides = !strcasecmp(tpl, "slides");
    if (!is_report && !is_brief && !is_memo && !is_slides)
        return report_err(err, "ERROR: write_report: unknown report template \"%s\" "
                               "(use report, brief, memo or slides).", tpl);

    const char *lang = (spec->lang && *spec->lang) ? spec->lang : "ru";
    int ru;
    if (!strcasecmp(lang, "ru")) ru = 1;
    else if (!strcasecmp(lang, "en")) ru = 0;
    else
        return report_err(err, "ERROR: write_report: unsupported lang \"%s\" "
                               "(use ru or en).", lang);

    char *title = NULL, *subtitle = NULL, *author = NULL, *date = NULL, *to = NULL;
    ReportSources srcs = {0};
    KlBuf doc = {0}, meta = {0}, list = {0};
    int rc = -1;

    if (clean_line(spec->title, REPORT_MAX_FIELD, "title", &title, err))
        goto done;
    if (!title) {
        report_err(err, "ERROR: write_report needs a non-empty \"title\".");
        goto done;
    }
    if (clean_line(spec->subtitle, REPORT_MAX_FIELD, "subtitle", &subtitle, err) ||
        clean_line(spec->author, REPORT_MAX_FIELD, "author", &author, err) ||
        clean_line(spec->date, REPORT_MAX_FIELD, "date", &date, err) ||
        clean_line(spec->to, REPORT_MAX_FIELD, "to", &to, err))
        goto done;

    int has_summary = has_nonspace(spec->summary);
    int has_content = has_nonspace(spec->content);
    if (!has_summary && !has_content) {
        report_err(err, "ERROR: write_report needs \"content\" or \"summary\".");
        goto done;
    }
    if (parse_sources(spec->sources_json, &srcs, err)) goto done;

    const char *lbl_summary = ru ? "Кратко" : "Summary";
    const char *lbl_sources = ru ? "Источники" : "Sources";
    const char *lbl_to = ru ? "Кому" : "To";
    const char *lbl_from = ru ? "От" : "From";
    const char *lbl_date = ru ? "Дата" : "Date";

    if (is_memo) {
        if (to) kl_buf_addf(&meta, "%s: %s", lbl_to, to);
        if (author) {
            if (meta.n) kl_buf_s(&meta, " \xC2\xB7 ");
            kl_buf_addf(&meta, "%s: %s", lbl_from, author);
        }
        if (date) {
            if (meta.n) kl_buf_s(&meta, " \xC2\xB7 ");
            kl_buf_addf(&meta, "%s: %s", lbl_date, date);
        }
    } else {
        if (author) kl_buf_s(&meta, author);
        if (date) {
            if (meta.n) kl_buf_s(&meta, " \xC2\xB7 ");
            kl_buf_s(&meta, date);
        }
    }

    int embed_title = !strcasecmp(fmt, "md") || !strcasecmp(fmt, "txt") ||
                      !strcasecmp(fmt, "pptx");
    if (embed_title && put_heading(&doc, 1, title)) goto oom;
    if (subtitle && put_raw(&doc, subtitle)) goto oom;
    if (meta.n && put_raw(&doc, meta.p)) goto oom;
    if (has_summary) {
        if (is_report || is_slides)
            if (put_heading(&doc, 2, lbl_summary)) goto oom;
        if (put_raw(&doc, spec->summary)) goto oom;
    }
    if (has_content) {
        if (is_slides && doc.n > 0)
            if (put_rule(&doc)) goto oom;
        if (put_raw(&doc, spec->content)) goto oom;
    }
    if (srcs.n > 0) {
        if (put_heading(&doc, 2, lbl_sources)) goto oom;
        for (int i = 0; i < srcs.n; i++)
            if (kl_buf_addf(&list, "%d. %s\n", i + 1, srcs.v[i])) goto oom;
        if (put_raw(&doc, list.p)) goto oom;
    }
    if (doc.n > REPORT_MAX_BYTES) {
        report_err(err, "ERROR: write_report: report is too large (%zu bytes, limit %d).",
                   doc.n, REPORT_MAX_BYTES);
        goto done;
    }

    if (!strcasecmp(fmt, "txt")) {
        KlBuf plain = {0};
        if (render_plain(doc.p ? doc.p : "", &plain) || !plain.p) {
            kl_buf_free(&plain);
            goto oom;
        }
        rc = agent_doc_write(spec->path, "txt", NULL, plain.p, out, err);
        kl_buf_free(&plain);
    } else if (!strcasecmp(fmt, "md")) {
        rc = agent_doc_write(spec->path, "md", NULL, doc.p, out, err);
    } else {
        rc = agent_doc_write(spec->path, fmt, title, doc.p, out, err);
    }
    goto done;

oom:
    report_err(err, "ERROR: write_report: out of memory.");
done:
    free(title);
    free(subtitle);
    free(author);
    free(date);
    free(to);
    report_sources_free(&srcs);
    kl_buf_free(&doc);
    kl_buf_free(&meta);
    kl_buf_free(&list);
    return rc;
}
