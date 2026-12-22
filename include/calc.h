// calc.h — safe arithmetic expression evaluator (no variables, shell or code).
#ifndef KEPLER_CALC_H
#define KEPLER_CALC_H

#include <stddef.h>

// Evaluate an arithmetic expression. Returns 0 and writes the formatted
// result to out on success; returns -1 and writes a short reason to err on
// failure (out may be empty). Angles are radians; postfix '%' divides by 100.
int calc_eval(const char *expr, char *out, size_t cap, char *err, size_t errcap);

#endif
