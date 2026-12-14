// onnx_probe — inventory an ONNX graph without onnxruntime.
//
//   onnx_probe model.onnx [--ops] [--tensors]
//
// Prints IR/opset, graph inputs/outputs, operator histogram and initializer
// totals. The histogram also says which operators the native executor covers
// on the CPU and on the card, and what share of the nodes can stay on device. This is the first step of the native audio path (T7.1): it shows
// exactly which operators the converter and kernels must support.
#include "onnx.h"
#include "onnx_exec.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t tensor_bytes(const OnnxTensor *t) {
    size_t es = onnx_dtype_size(t->dtype);
    size_t n = 1;
    for (int i = 0; i < t->n_dims; i++) {
        int64_t d = t->dims[i];
        if (d <= 0) return t->raw_bytes;
        if ((uint64_t)n > (uint64_t)-1 / (uint64_t)d) return t->raw_bytes;
        n *= (size_t)d;
    }
    if (!es) return t->raw_bytes;
    if (n > (size_t)-1 / es) return t->raw_bytes;
    return n * es;
}

static void print_shape(const OnnxValue *v) {
    printf("[");
    for (int i = 0; i < v->n_dims; i++) {
        if (i) printf(",");
        if (v->dims[i] == ONNX_DIM_UNKNOWN) printf("?");
        else printf("%lld", (long long)v->dims[i]);
    }
    printf("]");
}

static int op_cmp(const void *a, const void *b) {
    const char *const *x = a, *const *y = b;
    return strcmp(*x, *y);
}

static int have_op(int gpu, const char *name) {
    for (int i = 0, n = ox_op_count(gpu); i < n; i++)
        if (!strcmp(ox_op_name(gpu, i), name)) return 1;
    return 0;
}

static void op_histogram(const OnnxModel *m) {
    const char **ops = calloc((size_t)m->n_nodes, sizeof *ops);
    int n = 0;
    if (!ops) return;
    for (int i = 0; i < m->n_nodes; i++) {
        const char *op = m->nodes[i].op_type ? m->nodes[i].op_type : "?";
        int at = -1;
        for (int j = 0; j < n; j++) if (!strcmp(ops[j], op)) { at = j; break; }
        if (at < 0) ops[n++] = op;
    }
    qsort(ops, (size_t)n, sizeof *ops, op_cmp);
    printf("operators (%d distinct):\n", n);
    int missing_cpu = 0, uncovered_nodes = 0, all_miss_gpu = 0;
    for (int j = 0; j < n; j++) {
        int c = 0;
        for (int i = 0; i < m->n_nodes; i++)
            if (!strcmp(m->nodes[i].op_type ? m->nodes[i].op_type : "?", ops[j])) c++;
        int cpu = have_op(0, ops[j]);
        int gpu = have_op(1, ops[j]);
        if (!cpu) missing_cpu++;
        if (!gpu) { uncovered_nodes += c; all_miss_gpu++; }
        printf("  %-28s %5d  %s%s\n", ops[j], c,
               cpu ? "cpu" : "CPU-MISSING",
               gpu ? " gpu" : "");
    }
    printf("coverage: %d/%d nodes have a gpu kernel", m->n_nodes - uncovered_nodes,
           m->n_nodes);
    if (m->n_nodes)
        printf(" (%.1f%%)", 100.0 * (double)(m->n_nodes - uncovered_nodes) /
                                    (double)m->n_nodes);
    printf("; %d operator(s) cpu-only", all_miss_gpu);
    if (missing_cpu) printf(", %d NOT IMPLEMENTED", missing_cpu);
    printf("\n");
    free((void *)ops);
}

static int init_cmp(const void *a, const void *b) {
    const OnnxTensor *x = a, *y = b;
    size_t bx = tensor_bytes(x), by = tensor_bytes(y);
    return bx < by ? 1 : bx > by ? -1 : 0;
}

int main(int argc, char **argv) {
    const char *path = NULL;
    int want_ops = 0, want_tensors = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ops")) want_ops = 1;
        else if (!strcmp(argv[i], "--tensors")) want_tensors = 1;
        else if (argv[i][0] == '-') {
            fprintf(stderr, "onnx_probe: unknown option %s\n", argv[i]);
            return 2;
        } else path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage: onnx_probe FILE.onnx [--ops] [--tensors]\n");
        return 2;
    }
    char err[256];
    OnnxModel *m = onnx_load(path, err, sizeof err);
    if (!m) {
        fprintf(stderr, "onnx_probe: %s: %s\n", path, err);
        return 1;
    }

    printf("%s\n", path);
    printf("ir_version %lld  opset %lld  nodes %d  initializers %d\n",
           (long long)m->ir_version, (long long)m->opset, m->n_nodes,
           m->n_initializers);

    size_t total = 0, params = 0;
    for (int i = 0; i < m->n_initializers; i++) {
        total += tensor_bytes(&m->initializers[i]);
        params += tensor_bytes(&m->initializers[i]) / onnx_dtype_size(m->initializers[i].dtype);
    }
    printf("initializer bytes %.1f MB, elements %.2fM\n",
           (double)total / 1e6, (double)params / 1e6);

    printf("inputs:\n");
    for (int i = 0; i < m->n_inputs; i++) {
        printf("  %-36s %-4s ", m->inputs[i].name ? m->inputs[i].name : "?",
               onnx_dtype_name(m->inputs[i].dtype));
        print_shape(&m->inputs[i]);
        printf("\n");
    }
    printf("outputs:\n");
    for (int i = 0; i < m->n_outputs; i++) {
        printf("  %-36s %-4s ", m->outputs[i].name ? m->outputs[i].name : "?",
               onnx_dtype_name(m->outputs[i].dtype));
        print_shape(&m->outputs[i]);
        printf("\n");
    }

    if (want_ops || argc == 2) op_histogram(m);

    if (want_tensors) {
        OnnxTensor *sorted = malloc((size_t)m->n_initializers * sizeof *sorted);
        if (sorted) {
            memcpy(sorted, m->initializers, (size_t)m->n_initializers * sizeof *sorted);
            qsort(sorted, (size_t)m->n_initializers, sizeof *sorted, init_cmp);
            printf("largest initializers:\n");
            int lim = m->n_initializers < 12 ? m->n_initializers : 12;
            for (int i = 0; i < lim; i++) {
                printf("  %-40s %-4s [", sorted[i].name ? sorted[i].name : "?",
                       onnx_dtype_name(sorted[i].dtype));
                for (int d = 0; d < sorted[i].n_dims; d++)
                    printf("%s%lld", d ? "," : "", (long long)sorted[i].dims[d]);
                printf("] %.1f MB\n", (double)tensor_bytes(&sorted[i]) / 1e6);
            }
            free(sorted);
        }
    }

    onnx_free(m);
    return 0;
}
