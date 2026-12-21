// agent_planner.c — self-contained HTML dashboard for the local planner.
//
// The page is rendered entirely in C from read-only snapshots of the
// schedule and queue stores: a month calendar of the next reminder times,
// an upcoming/trigger panel, the persistent task queue and recent history.
// No scripts, external styles or network requests are embedded, so the file
// opens offline and is safe to inspect in a browser.
#include "agent_tools_internal.h"
#include "kl_util.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *const k_wd_short[7] = { "Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс" };
static const char *const k_months[12] = {
    "Январь", "Февраль", "Март", "Апрель", "Май", "Июнь",
    "Июль", "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"
};

static int html_escape(KlBuf *b, const char *s) {
    if (!s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        const char *repr = NULL;
        switch (*p) {
        case '&': repr = "&amp;"; break;
        case '<': repr = "&lt;"; break;
        case '>': repr = "&gt;"; break;
        case '"': repr = "&quot;"; break;
        case '\'': repr = "&#39;"; break;
        default: break;
        }
        if (repr) {
            if (kl_buf_s(b, repr) != 0) return -1;
        } else if (kl_buf_c(b, (char)*p) != 0) {
            return -1;
        }
    }
    return 0;
}

static void fmt_local(long long ts, char *out, size_t cap, const char *fmt) {
    if (!out || cap == 0) return;
    if (ts <= 0) {
        snprintf(out, cap, "—");
        return;
    }
    time_t t = (time_t)ts;
    struct tm tm;
    if (!localtime_r(&t, &tm) || !strftime(out, cap, fmt, &tm))
        snprintf(out, cap, "?");
}

static int is_leap(int y) {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

static int days_in_month(int y, int m) {
    static const int days[12] = { 31, 28, 31, 30, 31, 30,
                                  31, 31, 30, 31, 30, 31 };
    if (m == 2 && is_leap(y)) return 29;
    return days[m - 1];
}

// Monday = 0 ... Sunday = 6 for the first day of the month (local time).
static int first_weekday(int y, int m) {
    struct tm tm;
    memset(&tm, 0, sizeof tm);
    tm.tm_year = y - 1900;
    tm.tm_mon = m - 1;
    tm.tm_mday = 1;
    tm.tm_hour = 12;
    tm.tm_isdst = -1;
    if (mktime(&tm) == (time_t)-1) return 0;
    return (tm.tm_wday + 6) % 7;
}

static int same_day(long long ts, int y, int m, int d) {
    if (ts <= 0) return 0;
    time_t t = (time_t)ts;
    struct tm tm;
    if (!localtime_r(&t, &tm)) return 0;
    return tm.tm_year == y - 1900 && tm.tm_mon == m - 1 && tm.tm_mday == d;
}

static const char *job_kind(const AgentScheduleJobInfo *j) {
    if (j->event && *j->event) return "event";
    if (j->watch && *j->watch) return "watch";
    if (j->web && *j->web) return "web";
    if (j->cron && *j->cron) return "cron";
    if (j->every > 0) return "repeat";
    return "once";
}

static const char *kind_ru(const char *kind) {
    if (!strcmp(kind, "event")) return "событие";
    if (!strcmp(kind, "watch")) return "файл";
    if (!strcmp(kind, "web")) return "веб";
    if (!strcmp(kind, "cron")) return "cron";
    if (!strcmp(kind, "repeat")) return "повтор";
    return "разовое";
}

static const char *job_trigger_spec(const AgentScheduleJobInfo *j) {
    if (j->event && *j->event) return j->event;
    if (j->watch && *j->watch) return j->watch;
    if (j->web && *j->web) return j->web;
    return "";
}

static const char *job_trigger_kind(const AgentScheduleJobInfo *j) {
    if (j->event && *j->event) return "event";
    if (j->watch && *j->watch) return "watch";
    if (j->web && *j->web) return "web";
    return NULL;
}

static void fmt_every(long long sec, char *out, size_t cap) {
    if (sec <= 0) { snprintf(out, cap, "—"); return; }
    if (sec % 86400 == 0) snprintf(out, cap, "%lld дн.", sec / 86400);
    else if (sec % 3600 == 0) snprintf(out, cap, "%lld ч", sec / 3600);
    else if (sec % 60 == 0) snprintf(out, cap, "%lld мин", sec / 60);
    else snprintf(out, cap, "%lld с", sec);
}

static int job_ptr_cmp(const void *a, const void *b) {
    const AgentScheduleJobInfo *ja = *(const AgentScheduleJobInfo *const *)a;
    const AgentScheduleJobInfo *jb = *(const AgentScheduleJobInfo *const *)b;
    if (ja->due != jb->due) return ja->due < jb->due ? -1 : 1;
    if (ja->id != jb->id) return ja->id < jb->id ? -1 : 1;
    return 0;
}

static int status_group_cmp(const void *a, const void *b) {
    const AgentQueueTaskInfo *ta = *(const AgentQueueTaskInfo *const *)a;
    const AgentQueueTaskInfo *tb = *(const AgentQueueTaskInfo *const *)b;
    static const char *const order[] = { "running", "pending", "failed", "done" };
    int ra = 99, rb = 99;
    for (int i = 0; i < 4; i++) {
        if (ta->status && !strcmp(ta->status, order[i])) ra = i;
        if (tb->status && !strcmp(tb->status, order[i])) rb = i;
    }
    if (ra != rb) return ra < rb ? -1 : 1;
    if (ta->due != tb->due) return ta->due < tb->due ? -1 : 1;
    return ta->id < tb->id ? -1 : (ta->id > tb->id ? 1 : 0);
}

#define PUT(fmt, ...) do { if (kl_buf_addf(&b, fmt, __VA_ARGS__) != 0) goto oom; } while (0)
#define PUTS(s) do { if (kl_buf_s(&b, (s)) != 0) goto oom; } while (0)
#define ESC(s) do { if (html_escape(&b, (s)) != 0) goto oom; } while (0)

char *agent_planner_render_html_ex(long long now, int year, int month,
                                   const AgentScheduleSnapshot *sched,
                                   const AgentQueueSnapshot *queue,
                                   const AgentPlannerOptions *opts, char **err) {
    if (err) *err = NULL;
    if (!sched || year < 1970 || year > 9999 || month < 1 || month > 12) {
        if (err) *err = strdup("ERROR: invalid planner arguments.");
        return NULL;
    }
    AgentPlannerOptions defaults;
    memset(&defaults, 0, sizeof defaults);
    defaults.interactive = 1;
    if (!opts) opts = &defaults;
    const AgentScheduleJobInfo *jobs = sched->jobs;
    int njobs = sched->njobs;
    const AgentScheduleJobInfo **up = NULL, **trig = NULL;
    int nup = 0, ntrig = 0;
    if (njobs > 0) {
        up = calloc((size_t)njobs, sizeof *up);
        trig = calloc((size_t)njobs, sizeof *trig);
        if (!up || !trig) {
            free(up); free(trig);
            if (err) *err = strdup("ERROR: out of memory.");
            return NULL;
        }
        for (int i = 0; i < njobs; i++) {
            if (jobs[i].due > 0) up[nup++] = &jobs[i];
            else trig[ntrig++] = &jobs[i];
        }
        if (nup > 1) qsort(up, (size_t)nup, sizeof *up, job_ptr_cmp);
    }
    const AgentQueueTaskInfo **qtasks = NULL;
    int nqtasks = queue ? queue->ntasks : 0;
    if (nqtasks > 0) {
        qtasks = calloc((size_t)nqtasks, sizeof *qtasks);
        if (!qtasks) {
            free(up); free(trig);
            if (err) *err = strdup("ERROR: out of memory.");
            return NULL;
        }
        for (int i = 0; i < nqtasks; i++) qtasks[i] = &queue->tasks[i];
        qsort(qtasks, (size_t)nqtasks, sizeof *qtasks, status_group_cmp);
    }

    int qpending = 0, qrunning = 0, qdone = 0, qfailed = 0;
    for (int i = 0; i < nqtasks; i++) {
        const char *st = qtasks[i]->status ? qtasks[i]->status : "";
        if (!strcmp(st, "pending")) qpending++;
        else if (!strcmp(st, "running")) qrunning++;
        else if (!strcmp(st, "done")) qdone++;
        else if (!strcmp(st, "failed")) qfailed++;
    }

    char now_s[64], gen_s[64], next_s[64], ym[16];
    snprintf(ym, sizeof ym, "%04d-%02d", year, month);
    fmt_local(now, now_s, sizeof now_s, "%Y-%m-%d %H:%M");
    fmt_local((long long)time(NULL), gen_s, sizeof gen_s, "%Y-%m-%d %H:%M:%S %Z");
    long long next_due = 0;
    for (int i = 0; i < nup; i++)
        if (up[i]->due > now && (next_due == 0 || up[i]->due < next_due))
            next_due = up[i]->due;
    fmt_local(next_due, next_s, sizeof next_s, "%Y-%m-%d %H:%M");

    KlBuf b = {0};
    PUTS("<!DOCTYPE html>\n<html lang=\"ru\">\n<head>\n"
         "<meta charset=\"utf-8\">\n"
         "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
         "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; "
         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; "
         "form-action 'self'; base-uri 'none'\">\n");
    if (opts->served) {
        PUT("<meta name=\"kepler-revision\" content=\"%016llx\">\n",
            opts->revision);
    }
    PUTS("<title>Планировщик Kepler</title>\n"
         "<style>\n"
         ":root{--bg:#f4f6fb;--card:#fff;--ink:#1d2433;--muted:#687386;"
         "--line:#dfe5f0;--accent:#4263eb;--warn:#b45309;--bad:#b91c1c;"
         "--good:#1f7a4d;--soft:#eef2ff}\n"
         "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);"
         "font:15px/1.45 system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif}\n"
         "main{max-width:1180px;margin:0 auto;padding:24px 18px 48px}\n"
         "header{background:linear-gradient(135deg,#20305f,#4263eb);color:#fff;"
         "border-radius:16px;padding:20px 24px;margin-bottom:18px;"
         "box-shadow:0 8px 24px rgba(43,62,128,.18)}\n"
         "header h1{margin:0 0 6px;font-size:1.55rem}header .sub{opacity:.86;font-size:.92rem}\n"
         ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));"
         "gap:10px;margin:16px 0 18px}\n"
         ".stat{background:var(--card);border:1px solid var(--line);border-radius:12px;"
         "padding:12px 14px}.stat b{display:block;font-size:1.35rem}"
         ".stat span{color:var(--muted);font-size:.85rem}\n"
         ".grid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:18px}\n"
         "@media(max-width:900px){.grid{grid-template-columns:1fr}}\n"
         "section{background:var(--card);border:1px solid var(--line);border-radius:14px;"
         "padding:16px 18px;margin-bottom:18px;box-shadow:0 2px 8px rgba(30,45,90,.04)}\n"
         "section h2{margin:0 0 12px;font-size:1.1rem}\n"
         "table.cal{width:100%;border-collapse:collapse;table-layout:fixed}\n"
         "table.cal th{font-size:.78rem;color:var(--muted);font-weight:600;padding:4px 0 8px}\n"
         "table.cal td{vertical-align:top;height:92px;border:1px solid var(--line);"
         "border-radius:8px;padding:5px;width:14.28%;background:#fff}\n"
         "table.cal td.empty{border:0;background:transparent}\n"
         "table.cal td.today{border:2px solid var(--accent);background:var(--soft)}\n"
         ".dnum{font-size:.82rem;color:var(--muted);margin-bottom:3px}\n"
         "td.today .dnum{color:var(--accent);font-weight:700}\n"
         ".chip{display:inline-block;max-width:100%;overflow:hidden;text-overflow:ellipsis;"
         "white-space:nowrap;vertical-align:top;font-size:.72rem;line-height:1.25;"
         "padding:2px 6px;margin:1px 0;border-radius:999px;color:#fff;"
         "text-decoration:none;background:#64748b}\n"
         ".chip.repeat{background:#2563eb}.chip.cron{background:#7c3aed}"
         ".chip.watch{background:#b45309}.chip.web{background:#0f766e}"
         ".chip.event{background:#be185d}\n"
         ".job,.task{display:block;text-decoration:none;color:inherit;border:1px solid var(--line);"
         "border-radius:10px;padding:10px 12px;margin:8px 0;background:#fff}\n"
         ".job:hover,.task:hover{border-color:#b9c6e6}\n"
         ".job.overdue{border-color:#fecaca;background:#fff7f7}\n"
         ".job .top,.task .top{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}\n"
         ".job .id,.task .id{color:var(--muted);font-size:.8rem}\n"
         ".job .title,.task .title{font-weight:650;min-width:0;overflow-wrap:anywhere}\n"
         ".job .when,.task .when{margin-left:auto;color:var(--muted);font-size:.82rem;"
         "white-space:nowrap}\n"
         ".msg{margin-top:4px;white-space:pre-wrap;overflow-wrap:anywhere;color:#3b4557;"
         "font-size:.9rem}\n"
         ".meta{margin-top:4px;color:var(--muted);font-size:.78rem;overflow-wrap:anywhere}\n"
         ".kind{font-size:.74rem;font-weight:600;padding:1px 7px;border-radius:999px;"
         "color:#fff;background:#64748b}.kind.repeat{background:#2563eb}"
         ".kind.cron{background:#7c3aed}.kind.watch{background:#b45309}"
         ".kind.web{background:#0f766e}.kind.event{background:#be185d}\n"
         ".status{font-size:.72rem;font-weight:700;padding:1px 7px;border-radius:999px;"
         "background:#e5e7eb;color:#374151}.status.running{background:#dbeafe;color:#1d4ed8}"
         ".status.pending{background:#fef3c7;color:#92400e}"
         ".status.done{background:#dcfce7;color:#166534}"
         ".status.failed{background:#fee2e2;color:#991b1b}\n"
         ".empty{color:var(--muted);font-style:italic;margin:4px 0}\n"
         ".hint{color:var(--muted);font-size:.82rem;margin:6px 0 0}\n"
         ".toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 16px}\n"
         ".toolbar input[type=search]{flex:1 1 240px;min-width:0}\n"
         ".toolbar .hint{margin:0;flex-basis:100%}\n"
         "input,select,button{font:inherit}\n"
         "input[type=search],input[type=text],input[type=datetime-local],select{"
         "border:1px solid var(--line);border-radius:9px;padding:8px 10px;background:#fff;color:var(--ink)}\n"
         "input:focus,select:focus,button:focus-visible{outline:2px solid var(--accent);outline-offset:1px}\n"
         "button{border:0;border-radius:9px;padding:8px 13px;background:var(--accent);color:#fff;font-weight:650;cursor:pointer}\n"
         "button:hover{filter:brightness(1.08)}button.danger{background:#dc2626}\n"
         "button.ghost{background:#e5e7eb;color:var(--ink)}\n"
         ".notice{border-radius:12px;padding:11px 14px;margin:0 0 16px;background:#ecfdf5;"
         "color:#065f46;border:1px solid #a7f3d0;overflow-wrap:anywhere}\n"
         ".notice.error{background:#fef2f2;color:#991b1b;border-color:#fecaca}\n"
         ".sec-head{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:12px}\n"
         ".sec-head h2{margin:0}.monthnav{display:flex;gap:6px;flex-wrap:wrap}\n"
         ".monthnav a{text-decoration:none;color:var(--accent);border:1px solid var(--line);"
         "border-radius:8px;padding:4px 9px;font-size:.82rem;background:#fff}\n"
         ".monthnav a:hover{border-color:var(--accent)}\n"
         ".act{margin-top:8px;display:inline-flex;gap:6px;align-items:center}\n"
         ".act button{padding:5px 10px;font-size:.8rem}\n"
         ".addform{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));"
         "gap:10px;align-items:end}\n"
         ".addform label{display:flex;flex-direction:column;gap:4px;font-size:.82rem;color:var(--muted)}\n"
         ".addform .wide{grid-column:1/-1}.addform .submit{display:flex;align-items:end}\n"
         ".addform .submit button{width:100%}\n"
         "summary{cursor:pointer;font-size:1.05rem}\n"
         ".hint code{background:#eef2ff;border-radius:5px;padding:1px 5px}\n"
         "footer{color:var(--muted);font-size:.8rem;text-align:center;margin-top:22px}\n"
         "</style>\n</head>\n<body>\n<main>\n");

    PUTS("<header><h1>Планировщик Kepler</h1><div class=\"sub\">");
    ESC(now_s);
    PUTS(" · локальное время</div>");
    if (opts->served)
        PUTS("<div class=\"sub\"><a href=\"/settings\" style=\"color:#fff;"
             "border:1px solid rgba(255,255,255,.45);border-radius:9px;"
             "padding:6px 11px;text-decoration:none;background:rgba(255,255,255,.1)\">"
             "⚙ Настройки</a></div>");
    PUTS("</header>\n");
    if (opts->notice && *opts->notice) {
        PUTS("<div class=\"notice");
        if (opts->notice_is_error) PUTS(" error");
        PUTS("\" role=\"status\">");
        ESC(opts->notice);
        PUTS("</div>\n");
    }

    // Summary cards
    PUTS("<div class=\"cards\">");
    PUT("<div class=\"stat\"><b>%d</b><span>напоминаний</span></div>", nup);
    PUT("<div class=\"stat\"><b>%d</b><span>триггеров</span></div>", ntrig);
    PUT("<div class=\"stat\"><b>%d</b><span>задач в очереди</span></div>",
        qpending + qrunning);
    PUT("<div class=\"stat\"><b>%d</b><span>ошибок очереди</span></div>", qfailed);
    PUT("<div class=\"stat\"><b>%d</b><span>событий в истории</span></div>",
        sched->nhistory);
    PUTS("</div>\n");
    PUTS("<div class=\"hint\">Ближайшее срабатывание: <b>");
    ESC(next_s);
    PUTS("</b></div>\n");

    if (opts->interactive) {
        PUTS("<div class=\"toolbar\">"
             "<input id=\"planner-q\" type=\"search\" "
             "placeholder=\"Поиск по напоминаниям, триггерам, очереди и истории\" "
             "aria-label=\"Поиск\">"
             "<select id=\"planner-kind\" aria-label=\"Тип\">"
             "<option value=\"\">Все типы</option>"
             "<option value=\"once\">Разовые</option>"
             "<option value=\"repeat\">Повторы</option>"
             "<option value=\"cron\">Cron</option>"
             "<option value=\"event\">События</option>"
             "<option value=\"watch\">Файлы</option>"
             "<option value=\"web\">Веб</option>"
             "<option value=\"queue\">Очередь</option>"
             "<option value=\"history\">История</option>"
             "</select>"
             "<button type=\"button\" id=\"planner-clear\" "
             "class=\"ghost\">Сбросить</button>"
             "<span id=\"planner-count\" class=\"hint\" "
             "aria-live=\"polite\"></span></div>\n");
    }

    if (opts->served) {
        PUTS("<section><details open><summary><b>Добавить напоминание</b></summary>"
             "<form class=\"addform\" method=\"post\" action=\"/schedule/add?month=");
        PUTS(ym);
        PUTS("\">"
             "<input type=\"hidden\" name=\"csrf\" value=\"");
        ESC(opts->csrf ? opts->csrf : "");
        PUTS("\">"
             "<label>Заголовок<input type=\"text\" name=\"title\" "
             "maxlength=\"128\" placeholder=\"Необязательно\"></label>"
             "<label>Режим<select id=\"planner-mode\" name=\"mode\">"
             "<option value=\"in\">Через интервал</option>"
             "<option value=\"at\">На дату и время</option>"
             "<option value=\"cron\">Cron-расписание</option></select></label>"
             "<label class=\"wide\">Текст<input type=\"text\" name=\"message\" "
             "maxlength=\"4096\" required placeholder=\"Что напомнить\"></label>"
             "<label data-mode=\"in\">Через (30s/5m/2h/1d)"
             "<input type=\"text\" name=\"in\" value=\"30m\"></label>"
             "<label data-mode=\"at\">Дата и время (локально)"
             "<input type=\"datetime-local\" name=\"at\"></label>"
             "<label data-mode=\"cron\">Cron-выражение"
             "<input type=\"text\" name=\"cron\" maxlength=\"128\" "
             "placeholder=\"0 9 * * 1-5\"></label>"
             "<label data-mode=\"in at\">Повторять каждые (необязательно)"
             "<input type=\"text\" name=\"every\" placeholder=\"1d\"></label>"
             "<div class=\"submit\"><button type=\"submit\">Добавить</button></div>"
             "</form>"
             "<p class=\"hint\">Интервалы: секунды, <code>5m</code>, "
             "<code>2h</code>, <code>1d</code>, <code>1w</code>. Cron — 5 полей "
             "в локальном времени или <code>@daily</code>. Уведомление "
             "отправляет <code>notify-send</code>; озвучка доступна в "
             "<code>kepler daemon --speak</code>.</p>"
             "</details></section>\n");
    }

    PUTS("<div class=\"grid\"><div>\n");

    // Calendar
    PUTS("<section><div class=\"sec-head\"><h2>");
    ESC(k_months[month - 1]);
    PUT(" %d</h2>", year);
    if (opts->served) {
        int py = year, pm = month - 1;
        if (pm < 1) { pm = 12; py--; }
        int ny = year, nm = month + 1;
        if (nm > 12) { nm = 1; ny++; }
        PUTS("<nav class=\"monthnav\" aria-label=\"Месяц\">");
        if (py >= 1970)
            PUT("<a href=\"/?month=%04d-%02d\">← %s</a>", py, pm,
                k_months[pm - 1]);
        time_t tnow = (time_t)now;
        struct tm ctm;
        if (localtime_r(&tnow, &ctm))
            PUT("<a href=\"/?month=%04d-%02d\">Текущий месяц</a>",
                ctm.tm_year + 1900, ctm.tm_mon + 1);
        if (ny <= 9999)
            PUT("<a href=\"/?month=%04d-%02d\">%s →</a>", ny, nm,
                k_months[nm - 1]);
        PUTS("</nav>");
    }
    PUTS("</div>\n<table class=\"cal\"><thead><tr>");
    for (int i = 0; i < 7; i++) PUT("<th>%s</th>", k_wd_short[i]);
    PUTS("</tr></thead><tbody><tr>");
    int offset = first_weekday(year, month);
    int dcount = days_in_month(year, month);
    for (int i = 0; i < offset; i++) PUTS("<td class=\"empty\"></td>");
    int col = offset;
    int today_d = 0;
    {
        time_t t = (time_t)now;
        struct tm tm;
        if (localtime_r(&t, &tm) && tm.tm_year == year - 1900 &&
            tm.tm_mon == month - 1)
            today_d = tm.tm_mday;
    }
    for (int day = 1; day <= dcount; day++) {
        if (col == 7) { PUTS("</tr><tr>"); col = 0; }
        PUT("<td%s><div class=\"dnum\">%d</div>",
            day == today_d ? " class=\"today\"" : "", day);
        int shown = 0, total = 0;
        for (int i = 0; i < nup; i++) {
            if (!same_day(up[i]->due, year, month, day)) continue;
            total++;
            if (shown >= 3) continue;
            const char *kind = job_kind(up[i]);
            PUT("<a class=\"chip %s\" href=\"#job-%lld\" title=\"", kind,
                up[i]->id);
            ESC(up[i]->title);
            PUTS("\">"); ESC(up[i]->title); PUTS("</a> ");
            shown++;
        }
        if (total > shown) PUT("<div class=\"meta\">+%d</div>", total - shown);
        PUTS("</td>");
        col++;
    }
    while (col > 0 && col < 7) { PUTS("<td class=\"empty\"></td>"); col++; }
    PUTS("</tr></tbody></table></section>\n");

    // Triggers
    PUTS("<section><h2>Триггеры</h2>\n");
    if (ntrig == 0) {
        PUTS("<p class=\"empty\">Нет заданий на события, файлы или веб-страницы.</p>\n");
    } else {
        for (int i = 0; i < ntrig; i++) {
            const AgentScheduleJobInfo *j = trig[i];
            const char *tk = job_trigger_kind(j);
            if (!tk) tk = "once";
            const char *kind = job_kind(j);
            PUT("<div class=\"job\" id=\"job-%lld\" data-kind=\"%s\"><div class=\"top\">"
                "<span class=\"id\">#%lld</span>"
                "<span class=\"kind %s\">%s</span>"
                "<span class=\"title\">", j->id, kind, j->id, tk,
                kind_ru(tk));
            ESC(j->title);
            PUTS("</span></div>");
            if (j->message && *j->message) {
                PUTS("<div class=\"msg\">"); ESC(j->message); PUTS("</div>");
            }
            const char *spec = job_trigger_spec(j);
            if (*spec) {
                PUTS("<div class=\"meta\">условие: "); ESC(spec);
                if (j->event_sig && *j->event_sig) {
                    PUTS(" · состояние: "); ESC(j->event_sig);
                }
                PUTS("</div>");
            }
            if (opts->served) {
                PUTS("<form class=\"act\" method=\"post\" "
                     "action=\"/schedule/cancel?month=");
                PUTS(ym);
                PUTS("\"><input type=\"hidden\" name=\"csrf\" value=\"");
                ESC(opts->csrf ? opts->csrf : "");
                PUTS("\"><input type=\"hidden\" name=\"id\" value=\"");
                PUT("%lld", j->id);
                PUTS("\"><button class=\"danger\" type=\"submit\">"
                     "Отменить</button></form>");
            }
            PUTS("</div>\n");
        }
    }
    PUTS("</section>\n");
    PUTS("</div><div>\n");

    // Upcoming reminders
    PUTS("<section><div class=\"sec-head\"><h2>Ближайшие напоминания</h2>");
    if (opts->served) {
        PUTS("<form method=\"post\" action=\"/schedule/run?month=");
        PUTS(ym);
        PUTS("\"><input type=\"hidden\" name=\"csrf\" value=\"");
        ESC(opts->csrf ? opts->csrf : "");
        PUTS("\"><button class=\"ghost\" type=\"submit\">"
             "Запустить готовые</button></form>");
    }
    PUTS("</div>\n");
    if (nup == 0) {
        PUTS("<p class=\"empty\">Напоминаний пока нет. "
             "Добавьте: <code>kepler schedule add ...</code></p>\n");
    } else {
        for (int i = 0; i < nup; i++) {
            const AgentScheduleJobInfo *j = up[i];
            const char *kind = job_kind(j);
            int overdue = j->due <= now;
            char when[64], meta[160];
            fmt_local(j->due, when, sizeof when, "%Y-%m-%d %H:%M");
            PUT("<div class=\"job%s\" id=\"job-%lld\" data-kind=\"%s\">"
                "<div class=\"top\"><span class=\"id\">#%lld</span>"
                "<span class=\"kind %s\">%s</span>"
                "<span class=\"title\">",
                overdue ? " overdue" : "", j->id, kind, j->id, kind,
                kind_ru(kind));
            ESC(j->title);
            PUT("<span class=\"when\">%s%s</span></div>", when,
                overdue ? " · просрочено" : "");
            if (j->message && *j->message) {
                PUTS("<div class=\"msg\">"); ESC(j->message); PUTS("</div>");
            }
            meta[0] = 0;
            if (j->cron && *j->cron) {
                snprintf(meta, sizeof meta, "cron: %s", j->cron);
            } else if (j->every > 0) {
                char ev[64];
                fmt_every(j->every, ev, sizeof ev);
                snprintf(meta, sizeof meta, "каждые %s", ev);
            } else if (j->watch && *j->watch) {
                snprintf(meta, sizeof meta, "файл: %s", j->watch);
            } else if (j->web && *j->web) {
                snprintf(meta, sizeof meta, "веб: %s", j->web);
            } else if (j->event && *j->event) {
                snprintf(meta, sizeof meta, "событие: %s", j->event);
            } else {
                snprintf(meta, sizeof meta, "разовое напоминание");
            }
            PUTS("<div class=\"meta\">"); ESC(meta);
            if (j->fired > 0) PUT(" · срабатываний: %lld", j->fired);
            PUTS("</div>");
            if (opts->served) {
                PUTS("<form class=\"act\" method=\"post\" "
                     "action=\"/schedule/cancel?month=");
                PUTS(ym);
                PUTS("\"><input type=\"hidden\" name=\"csrf\" value=\"");
                ESC(opts->csrf ? opts->csrf : "");
                PUTS("\"><input type=\"hidden\" name=\"id\" value=\"");
                PUT("%lld", j->id);
                PUTS("\"><button class=\"danger\" type=\"submit\">"
                     "Отменить</button></form>");
            }
            PUTS("</div>\n");
        }
    }
    PUTS("</section>\n");

    // Queue
    PUTS("<section><div class=\"sec-head\"><h2>Очередь задач</h2>");
    if (opts->served) {
        PUTS("<form method=\"post\" action=\"/queue/clear?month=");
        PUTS(ym);
        PUTS("\"><input type=\"hidden\" name=\"csrf\" value=\"");
        ESC(opts->csrf ? opts->csrf : "");
        PUTS("\"><button class=\"ghost\" type=\"submit\">"
             "Очистить завершённые</button></form>");
    }
    PUTS("</div>\n");
    if (nqtasks == 0) {
        PUTS("<p class=\"empty\">Очередь пуста.</p>\n");
    } else {
        for (int i = 0; i < nqtasks; i++) {
            const AgentQueueTaskInfo *t = qtasks[i];
            const char *st = t->status ? t->status : "pending";
            char when[64], meta[200];
            fmt_local(t->due, when, sizeof when, "%Y-%m-%d %H:%M");
            PUT("<div class=\"task\" data-kind=\"queue\" data-status=\"%s\">"
                "<div class=\"top\"><span class=\"id\">#%lld</span>"
                "<span class=\"status %s\">%s</span>"
                "<span class=\"title\">", st, t->id, st, st);
            ESC(t->label ? t->label : "");
            PUT("<span class=\"when\">%s</span></div>", when);
            snprintf(meta, sizeof meta, "попытки %d/%d · таймаут %lld с · due %s",
                     t->attempts, t->max_attempts, t->timeout, when);
            PUTS("<div class=\"meta\">"); ESC(meta);
            if ((!strcmp(st, "done") || !strcmp(st, "failed")))
                PUT(" · код %d", t->exit_code);
            PUTS("</div>");
            if (t->error && *t->error) {
                PUTS("<div class=\"msg\">"); ESC(t->error); PUTS("</div>");
            }
            if (opts->served && strcmp(st, "running") != 0) {
                PUTS("<form class=\"act\" method=\"post\" "
                     "action=\"/queue/cancel?month=");
                PUTS(ym);
                PUTS("\"><input type=\"hidden\" name=\"csrf\" value=\"");
                ESC(opts->csrf ? opts->csrf : "");
                PUTS("\"><input type=\"hidden\" name=\"id\" value=\"");
                PUT("%lld", t->id);
                PUTS("\"><button class=\"danger\" type=\"submit\">");
                PUTS(!strcmp(st, "pending") ? "Отменить" : "Удалить");
                PUTS("</button></form>");
            }
            PUTS("</div>\n");
        }
    }
    PUTS("</section>\n");

    // History (newest first)
    PUTS("<section><h2>История срабатываний</h2>\n");
    if (sched->nhistory == 0) {
        PUTS("<p class=\"empty\">Событий пока нет.</p>\n");
    } else {
        for (int i = sched->nhistory - 1; i >= 0; i--) {
            const AgentScheduleHistInfo *h = &sched->history[i];
            char when[64];
            fmt_local(h->at, when, sizeof when, "%Y-%m-%d %H:%M");
            PUT("<div class=\"job\" data-kind=\"history\">"
                "<div class=\"top\"><span class=\"id\">#%lld</span>"
                "<span class=\"title\">", h->id);
            ESC(h->title ? h->title : "");
            PUT("<span class=\"when\">%s</span></div>", when);
            if (h->message && *h->message) {
                PUTS("<div class=\"msg\">"); ESC(h->message); PUTS("</div>");
            }
            PUTS("<div class=\"meta\">уведомление: "); ESC(h->notify);
            if (h->missed > 0) PUT(" · пропущено: %lld", h->missed);
            if (h->event && *h->event) {
                PUTS(" · событие: "); ESC(h->event);
            }
            if (h->watch && *h->watch) {
                PUTS(" · файл: "); ESC(h->watch);
            }
            if (h->web && *h->web) {
                PUTS(" · веб: "); ESC(h->web);
            }
            if (h->error && *h->error) { PUTS(" · ошибка: "); ESC(h->error); }
            PUTS("</div></div>\n");
        }
    }
    PUTS("</section>\n</div></div>\n");

    PUTS("<footer>Сгенерировано ");
    ESC(gen_s);
    if (opts->served)
        PUTS(" · kepler planner · локальный веб-планировщик</footer>\n</main>\n");
    else
        PUTS(" · kepler planner · только чтение данных планировщика</footer>\n</main>\n");

    if (opts->interactive) {
        PUTS("<script>\n(function(){"
             "var q=document.getElementById('planner-q');"
             "if(!q)return;"
             "var k=document.getElementById('planner-kind');"
             "var cnt=document.getElementById('planner-count');"
             "var items=Array.prototype.slice.call(document.querySelectorAll('.job,.task'));"
             "function apply(){"
             "var text=(q.value||'').trim().toLowerCase();"
             "var kind=k?k.value:'';"
             "var shown=0;"
             "for(var i=0;i<items.length;i++){"
             "var el=items[i];"
             "var ok=(!kind||el.getAttribute('data-kind')===kind)&&"
             "(!text||el.textContent.toLowerCase().indexOf(text)>=0);"
             "el.style.display=ok?'':'none';"
             "if(ok)shown++;"
             "}"
             "if(cnt)cnt.textContent='Показано: '+shown+' из '+items.length;"
             "}"
             "q.addEventListener('input',apply);"
             "if(k)k.addEventListener('change',apply);"
             "var clr=document.getElementById('planner-clear');"
             "if(clr)clr.addEventListener('click',function(){"
             "q.value='';if(k)k.value='';apply();q.focus();"
             "});"
             "apply();"
             "var mode=document.getElementById('planner-mode');"
             "if(mode){"
             "function syncMode(){"
             "var v=mode.value;"
             "var labels=document.querySelectorAll('[data-mode]');"
             "for(var j=0;j<labels.length;j++){"
             "var lab=labels[j];"
             "var on=(' '+lab.getAttribute('data-mode')+' ').indexOf(' '+v+' ')>=0;"
             "lab.style.display=on?'':'none';"
             "var inp=lab.querySelector('input');"
             "if(inp)inp.disabled=!on;"
             "}"
             "}"
             "mode.addEventListener('change',syncMode);"
             "syncMode();"
             "}"
             "})();\n");
        if (opts->served) {
            PUTS("(function(){"
                 "var m=document.querySelector('meta[name=\"kepler-revision\"]');"
                 "if(!m||location.protocol==='file:')return;"
                 "var rev=m.getAttribute('content');"
                 "function check(){"
                 "if(document.hidden)return;"
                 "var ae=document.activeElement;"
                 "if(ae&&/^(INPUT|TEXTAREA|SELECT)$/.test(ae.tagName))return;"
                 "fetch('/api/revision',{cache:'no-store'})"
                 ".then(function(r){return r.ok?r.json():null;})"
                 ".then(function(j){"
                 "if(j&&j.revision&&j.revision!==rev)location.reload();"
                 "}).catch(function(){});"
                 "}"
                 "setInterval(check,4000);"
                 "})();\n");
        }
        PUTS("</script>\n");
    }
    PUTS("</body>\n</html>\n");

    free(up);
    free(trig);
    free(qtasks);
    return b.p ? b.p : strdup("");
oom:
    kl_buf_free(&b);
    free(up);
    free(trig);
    free(qtasks);
    if (err) *err = strdup("ERROR: out of memory.");
    return NULL;
}

char *agent_planner_render_html(long long now, int year, int month,
                                const AgentScheduleSnapshot *sched,
                                const AgentQueueSnapshot *queue, char **err) {
    return agent_planner_render_html_ex(now, year, month, sched, queue, NULL, err);
}
