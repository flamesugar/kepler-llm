// agent_shot.c — screenshot capture backend (window/desktop tools and
// headless Playwright) for the local agent tools (split from agent_tools.c).
#include "agent_tools.h"
#include "agent_tools_internal.h"
#include "clocksub.h"
#include "kl_util.h"
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

// Run argv to completion with a deadline; stdout/stderr are discarded.
static int run_capture(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        setpgid(0, 0);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDOUT_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        execvp(argv[0], argv);
        _exit(127);
    }
    setpgid(pid, pid);
    long deadline = kllm_mono_ms() + 60000;
    for (;;) {
        int st;
        pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid) return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
        if (agent_tools_interrupt_flag() && *agent_tools_interrupt_flag()) { kill(-pid, SIGKILL); waitpid(pid, &st, 0); return -1; }
        if (kllm_mono_ms() > deadline) { kill(-pid, SIGKILL); waitpid(pid, &st, 0); return -1; }
        usleep(50 * 1000);
    }
}

static int file_ok(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

// 0 if `py -c "import MODULE"` succeeds.
static int py_has(const char *py, const char *mod) {
    char code[128];
    snprintf(code, sizeof code, "import %s", mod);
    pid_t pid = fork();
    if (pid < 0) return 0;
    if (pid == 0) {
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDOUT_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        char *av[] = { (char *)py, "-c", code, NULL };
        execvp(py, av);
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid) return 0;
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

// Find a Python that can import `mod`: explicit override, active venv, the
// project venv, ~/.venv, any ~/*/.venv, then PATH python3.
static int find_py(const char *mod, char *out, size_t cap) {
    const char *cand[8];
    int n = 0;
    char venv[PATH_MAX], cwd[PATH_MAX], home_venv[PATH_MAX];
    const char *e = getenv("KEPLER_PYTHON");
    if (e && *e) cand[n++] = e;
    const char *v = getenv("VIRTUAL_ENV");
    if (v && *v) { snprintf(venv, sizeof venv, "%s/bin/python", v); cand[n++] = venv; }
    if (getcwd(cwd, sizeof cwd)) {
        static char proj[PATH_MAX];
        snprintf(proj, sizeof proj, "%s/.venv/bin/python", cwd);
        cand[n++] = proj;
    }
    const char *h = getenv("HOME");
    if (h) { snprintf(home_venv, sizeof home_venv, "%s/.venv/bin/python", h); cand[n++] = home_venv; }
    cand[n++] = "python3";
    for (int i = 0; i < n; i++) {
        if (!cand[i]) continue;
        // Bare names ("python3") are looked up in PATH by execvp; only check
        // access() for explicit paths.
        if (strchr(cand[i], '/') && access(cand[i], X_OK) != 0) continue;
        if (py_has(cand[i], mod)) { snprintf(out, cap, "%s", cand[i]); return 0; }
    }
    if (h) {
        char pat[PATH_MAX];
        snprintf(pat, sizeof pat, "%s/*/.venv/bin/python", h);
        glob_t g;
        if (glob(pat, 0, NULL, &g) == 0) {
            for (size_t i = 0; i < g.gl_pathc; i++)
                if (py_has(g.gl_pathv[i], mod)) {
                    snprintf(out, cap, "%s", g.gl_pathv[i]);
                    globfree(&g);
                    return 0;
                }
            globfree(&g);
        }
    }
    return -1;
}

// Write `script` to a temp file, run `py file args...`, remove the script.
static int run_py_script(const char *py, const char *script, const char *const *args) {
    char path[PATH_MAX];
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    snprintf(path, sizeof path, "%s/kepler-cap-%d.py", dir, (int)getpid());
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    int bad = fputs(script, f) < 0 || fclose(f) != 0;
    if (bad) { unlink(path); return -1; }
    char *av[8];
    int n = 0;
    av[n++] = (char *)py;
    av[n++] = path;
    while (args && *args && n < 7) av[n++] = (char *)*args++;
    av[n] = NULL;
    int rc = run_capture(av);
    unlink(path);
    return rc;
}

// GNOME/Wayland: xdg-desktop-portal screenshot, no dialog (interactive=false).
static const char g_portal_py[] =
    "import sys, gi, urllib.parse, shutil\n"
    "gi.require_version('Gio','2.0')\n"
    "from gi.repository import Gio, GLib\n"
    "out = sys.argv[1]\n"
    "bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)\n"
    "loop = GLib.MainLoop(); res = {'done': False, 'uri': None, 'resp': None}\n"
    "def cb(conn, sender, obj, iface, sig, params, *a):\n"
    "    r, u = params.unpack()\n"
    "    res['resp'] = r; res['uri'] = u.get('uri'); res['done'] = True; loop.quit()\n"
    "bus.signal_subscribe('org.freedesktop.portal.Desktop', 'org.freedesktop.portal.Request',\n"
    "                     'Response', None, None, Gio.DBusSignalFlags.NONE, cb)\n"
    "try:\n"
    "    bus.call_sync('org.freedesktop.portal.Desktop', '/org/freedesktop/portal/desktop',\n"
    "                  'org.freedesktop.portal.Screenshot', 'Screenshot',\n"
    "                  GLib.Variant('(sa{sv})', ('', {})), GLib.VariantType('(o)'),\n"
    "                  Gio.DBusCallFlags.NONE, -1, None)\n"
    "except Exception as e:\n"
    "    sys.stderr.write('portal: ' + repr(e) + '\\n')\n"
    "    sys.exit(2)\n"
    "def stop():\n"
    "    if not res['done']: loop.quit()\n"
    "    return False\n"
    "GLib.timeout_add_seconds(30, stop)\n"
    "loop.run()\n"
    "if res['resp'] != 0 or not res['uri']:\n"
    "    sys.exit(3)\n"
    "src = urllib.parse.unquote(urllib.parse.urlparse(res['uri']).path)\n"
    "shutil.copy(src, out)\n";

// Playwright: render a page in headless Chromium and screenshot it.
static const char g_playwright_py[] =
    "import sys\n"
    "from playwright.sync_api import sync_playwright\n"
    "url, out = sys.argv[1], sys.argv[2]\n"
    "with sync_playwright() as p:\n"
    "    b = p.chromium.launch(args=['--no-sandbox'])\n"
    "    pg = b.new_page(viewport={'width': 1280, 'height': 900})\n"
    "    try:\n"
    "        pg.goto(url, wait_until='networkidle', timeout=45000)\n"
    "    except Exception:\n"
    "        pg.goto(url, wait_until='load', timeout=45000)\n"
    "    pg.screenshot(path=out, full_page=True)\n"
    "    b.close()\n";

int agent_capture_url(const char *url, const char *path) {
    char py[PATH_MAX];
    if (find_py("playwright", py, sizeof py)) return -1;
    const char *args[] = { url, path, NULL };
    return run_py_script(py, g_playwright_py, args);
}

int agent_capture_desktop(const char *path) {
    const char *way = getenv("WAYLAND_DISPLAY");
    char *p = (char *)path;
#define TRY(...) do { char *av[] = { __VA_ARGS__ }; \
        if (run_capture(av) == 0 && file_ok(path)) return 0; } while (0)
    if (way && *way) TRY("grim", p, NULL);
    TRY("gnome-screenshot", "-f", p, NULL);
    TRY("spectacle", "-b", "-n", "-o", p, NULL);
    TRY("scrot", "-o", p, NULL);
    TRY("maim", p, NULL);
    TRY("import", "-window", "root", p, NULL);
    {
        char py[PATH_MAX];
        if (find_py("gi", py, sizeof py) == 0) {
            const char *args[] = { path, NULL };
            if (run_py_script(py, g_portal_py, args) == 0 && file_ok(path)) return 0;
        }
    }
    {
        const char *d = getenv("DISPLAY");
        if (d && *d)
            TRY("ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab",
                "-i", (char *)d, "-frames:v", "1", p, NULL);
    }
#undef TRY
    return -1;
}

int agent_tool_screenshot(const char *args, char **out) {
    char url[2048] = "", raw[PATH_MAX] = "", path[PATH_MAX] = "", target[32] = "";
    agent_arg_str(args, "url", url, sizeof url);
    agent_arg_str(args, "target", target, sizeof target);
    if (agent_arg_str(args, "path", raw, sizeof raw)) raw[0] = 0;
    if (raw[0] && agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    if (!path[0]) {
        const char *dir = getenv("XDG_RUNTIME_DIR");
        if (!dir || !*dir) dir = "/tmp";
        snprintf(path, sizeof path, "%s/kepler-shot-%d-%lld.png", dir, (int)getpid(), kllm_mono_ms());
    }
    if (url[0] && strncmp(url, "http", 4)) {
        *out = kl_asprintf("ERROR: screenshot url must start with http:// or https://");
        return -1;
    }
    int active = !strcmp(target, "active") || !strcmp(target, "window");
    if (target[0] && !active && strcmp(target, "desktop") && strcmp(target, "screen")) {
        *out = kl_asprintf("ERROR: screenshot target must be \"active\" or \"desktop\"");
        return -1;
    }
    if (url[0] && active) {
        *out = kl_asprintf("ERROR: screenshot target=active cannot be combined with url");
        return -1;
    }
    int rc;
    int fell_back = 0;
    char *fall_err = NULL;
    if (url[0]) {
        rc = agent_capture_url(url, path);
    } else if (active) {
        rc = agent_desktop_capture_active(path, &fell_back, &fall_err);
    } else {
        rc = agent_capture_desktop(path);
    }
    if (rc || !file_ok(path)) {
        const char *why = url[0] ? "Playwright is not installed or the page failed to load"
                                 : active && fall_err
                                     ? fall_err
                                     : "no screenshot backend worked (install grim/gnome-screenshot, or python3-gi for the GNOME portal)";
        *out = kl_asprintf("ERROR: screenshot failed: %s.", why);
        free(fall_err);
        return -1;
    }
    if (fell_back && fall_err) {
        *out = kl_asprintf("%s.\nScreenshot saved to %s.\n" RT_IMG_OPEN "%s" RT_IMG_CLOSE,
                           fall_err, path, path);
        free(fall_err);
        return 0;
    }
    free(fall_err);
    *out = kl_asprintf("Screenshot saved to %s.\n" RT_IMG_OPEN "%s" RT_IMG_CLOSE, path, path);
    return 0;
}

