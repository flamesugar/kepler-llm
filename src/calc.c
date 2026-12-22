// calc.c — small recursive-descent arithmetic evaluator for the calculate
// tool. Only numbers, operators and a fixed set of pure functions are
// accepted: no variables, code execution, locale-dependent parsing or shell.
#include "calc.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define CALC_MAX_EXPR 1024
#define CALC_MAX_NAME 32
#define CALC_MAX_ARGS 4

typedef struct {
    const char *p;
    int failed;
    char err[160];
} CalcParser;

static void calc_fail(CalcParser *c, const char *fmt, ...) {
    if (c->failed) return;
    c->failed = 1;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof c->err, fmt, ap);
    va_end(ap);
}

static void calc_skip(CalcParser *c) {
    while (isspace((unsigned char)*c->p)) c->p++;
}

static double calc_expr(CalcParser *c);
static double calc_unary(CalcParser *c);

static int calc_ident(CalcParser *c, char *out, size_t cap) {
    calc_skip(c);
    if (!isalpha((unsigned char)*c->p) && *c->p != '_') return -1;
    size_t n = 0;
    while (isalnum((unsigned char)*c->p) || *c->p == '_') {
        if (n + 1 < cap) out[n++] = (char)tolower((unsigned char)*c->p);
        c->p++;
    }
    out[n] = 0;
    return 0;
}

static double calc_call(CalcParser *c, const char *name) {
    double a[CALC_MAX_ARGS] = {0};
    int n = 0;
    calc_skip(c);
    if (*c->p != '(') {
        // Bare constants.
        if (!strcmp(name, "pi")) return 3.14159265358979323846;
        if (!strcmp(name, "tau")) return 6.28318530717958647692;
        if (!strcmp(name, "e")) return 2.71828182845904523536;
        calc_fail(c, "unknown name '%s'", name);
        return 0;
    }
    c->p++;
    calc_skip(c);
    if (*c->p != ')') {
        for (;;) {
            if (n >= CALC_MAX_ARGS) {
                calc_fail(c, "too many arguments to %s()", name);
                return 0;
            }
            double v = calc_expr(c);
            if (c->failed) return 0;
            a[n++] = v;
            calc_skip(c);
            if (*c->p == ',') { c->p++; continue; }
            break;
        }
    }
    if (*c->p != ')') {
        calc_fail(c, "expected ')' after %s() arguments", name);
        return 0;
    }
    c->p++;
    if (n == 0) {
        calc_fail(c, "%s() needs an argument", name);
        return 0;
    }
    double r = 0;
    int need = 1;
    if (!strcmp(name, "sqrt") && n == 1) r = sqrt(a[0]);
    else if (!strcmp(name, "cbrt") && n == 1) r = cbrt(a[0]);
    else if ((!strcmp(name, "abs") || !strcmp(name, "fabs")) && n == 1) r = fabs(a[0]);
    else if (!strcmp(name, "round") && n == 1) r = round(a[0]);
    else if (!strcmp(name, "floor") && n == 1) r = floor(a[0]);
    else if (!strcmp(name, "ceil") && n == 1) r = ceil(a[0]);
    else if (!strcmp(name, "trunc") && n == 1) r = trunc(a[0]);
    else if ((!strcmp(name, "ln") || !strcmp(name, "log")) && n == 1) r = log(a[0]);
    else if (!strcmp(name, "log2") && n == 1) r = log2(a[0]);
    else if (!strcmp(name, "log10") && n == 1) r = log10(a[0]);
    else if (!strcmp(name, "exp") && n == 1) r = exp(a[0]);
    else if (!strcmp(name, "sin") && n == 1) r = sin(a[0]);
    else if (!strcmp(name, "cos") && n == 1) r = cos(a[0]);
    else if (!strcmp(name, "tan") && n == 1) r = tan(a[0]);
    else if (!strcmp(name, "asin") && n == 1) r = asin(a[0]);
    else if (!strcmp(name, "acos") && n == 1) r = acos(a[0]);
    else if (!strcmp(name, "atan") && n == 1) r = atan(a[0]);
    else if (!strcmp(name, "sinh") && n == 1) r = sinh(a[0]);
    else if (!strcmp(name, "cosh") && n == 1) r = cosh(a[0]);
    else if (!strcmp(name, "tanh") && n == 1) r = tanh(a[0]);
    else if (!strcmp(name, "pow") && n == 2) { r = pow(a[0], a[1]); need = 2; }
    else if (!strcmp(name, "mod") && n == 2) { r = fmod(a[0], a[1]); need = 2; }
    else if (!strcmp(name, "atan2") && n == 2) { r = atan2(a[0], a[1]); need = 2; }
    else if (!strcmp(name, "hypot") && n == 2) { r = hypot(a[0], a[1]); need = 2; }
    else if (!strcmp(name, "min") && n == 2) { r = a[0] < a[1] ? a[0] : a[1]; need = 2; }
    else if (!strcmp(name, "max") && n == 2) { r = a[0] > a[1] ? a[0] : a[1]; need = 2; }
    else if (!strcmp(name, "clamp") && n == 3) {
        r = a[0] < a[1] ? a[1] : (a[0] > a[2] ? a[2] : a[0]);
        need = 3;
    } else {
        calc_fail(c, "unknown function '%s' or wrong number of arguments", name);
        return 0;
    }
    if (n != need) {
        calc_fail(c, "%s() expects %d argument%s, got %d",
                  name, need, need == 1 ? "" : "s", n);
        return 0;
    }
    if (!isfinite(r)) {
        calc_fail(c, "math domain error in %s()", name);
        return 0;
    }
    return r;
}

static double calc_primary(CalcParser *c) {
    calc_skip(c);
    if (*c->p == '(') {
        c->p++;
        double v = calc_expr(c);
        if (c->failed) return 0;
        calc_skip(c);
        if (*c->p != ')') {
            calc_fail(c, "missing ')'");
            return 0;
        }
        c->p++;
        return v;
    }
    if (isdigit((unsigned char)*c->p) ||
        (*c->p == '.' && isdigit((unsigned char)c->p[1]))) {
        errno = 0;
        char *end = NULL;
        double v = strtod(c->p, &end);
        if (end == c->p) {
            calc_fail(c, "bad number");
            return 0;
        }
        if (errno == ERANGE || !isfinite(v)) {
            calc_fail(c, "number out of range");
            return 0;
        }
        c->p = end;
        return v;
    }
    char name[CALC_MAX_NAME] = "";
    if (calc_ident(c, name, sizeof name) == 0)
        return calc_call(c, name);
    calc_fail(c, "expected a number, name or '('");
    return 0;
}

// primary with postfix '%' (divide by 100): 200*15% = 30.
static double calc_postfix(CalcParser *c) {
    double v = calc_primary(c);
    if (c->failed) return 0;
    for (;;) {
        calc_skip(c);
        if (*c->p != '%') break;
        c->p++;
        v *= 0.01;
    }
    return v;
}

static double calc_power(CalcParser *c) {
    double base = calc_postfix(c);
    if (c->failed) return 0;
    calc_skip(c);
    if (*c->p != '^') return base;
    c->p++;
    double expv = calc_unary(c);   // right-associative, allows 2^-3
    if (c->failed) return 0;
    double r = pow(base, expv);
    if (!isfinite(r)) {
        calc_fail(c, "math domain error in '^'");
        return 0;
    }
    return r;
}

static double calc_unary(CalcParser *c) {
    calc_skip(c);
    if (*c->p == '+') { c->p++; return calc_unary(c); }
    if (*c->p == '-') { c->p++; return -calc_unary(c); }
    return calc_power(c);
}

static double calc_term(CalcParser *c) {
    double v = calc_unary(c);
    while (!c->failed) {
        calc_skip(c);
        char op = *c->p;
        if (op != '*' && op != '/') break;
        c->p++;
        double rhs = calc_unary(c);
        if (c->failed) return 0;
        if (op == '*') {
            v *= rhs;
            if (!isfinite(v)) {
                calc_fail(c, "result is not finite");
                return 0;
            }
        } else {
            if (rhs == 0.0) {
                calc_fail(c, "division by zero");
                return 0;
            }
            v /= rhs;
        }
    }
    return v;
}

static double calc_expr(CalcParser *c) {
    double v = calc_term(c);
    while (!c->failed) {
        calc_skip(c);
        char op = *c->p;
        if (op != '+' && op != '-') break;
        c->p++;
        double rhs = calc_term(c);
        if (c->failed) return 0;
        v = op == '+' ? v + rhs : v - rhs;
        if (!isfinite(v)) {
            calc_fail(c, "result is not finite");
            return 0;
        }
    }
    return v;
}

int calc_eval(const char *expr, char *out, size_t cap, char *err, size_t errcap) {
    if (out && cap) out[0] = 0;
    if (err && errcap) err[0] = 0;
    if (!expr) {
        if (err && errcap) snprintf(err, errcap, "empty expression");
        return -1;
    }
    size_t len = strlen(expr);
    if (len == 0) {
        if (err && errcap) snprintf(err, errcap, "empty expression");
        return -1;
    }
    if (len > CALC_MAX_EXPR) {
        if (err && errcap) snprintf(err, errcap, "expression is too long");
        return -1;
    }
    CalcParser c = { expr, 0, "" };
    double v = calc_expr(&c);
    if (!c.failed) {
        calc_skip(&c);
        if (*c.p) calc_fail(&c, "unexpected trailing input");
    }
    if (!c.failed && !isfinite(v)) calc_fail(&c, "result is not finite");
    if (c.failed) {
        if (err && errcap) snprintf(err, errcap, "%s", c.err);
        return -1;
    }
    if (v == 0.0) v = 0.0;   // drop the sign of -0
    if (!out || !cap) return 0;
    if (fabs(v) < 1e15 && v == trunc(v))
        snprintf(out, cap, "%.0f", v);
    else
        snprintf(out, cap, "%.12g", v);
    return 0;
}
