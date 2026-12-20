// pipeline.c — see pipeline.h.
#include "pipeline.h"

#include "model_dir.h"
#include "onnx_gpu.h"
#include "pipelines.h"

#include <stdio.h>
#include <string.h>

int pipeline_resolve(OnnxPipeline *p, const char *kind, const char *model_arg,
                     const char *env_manifest,
                     const char *default_graph, const char *default_graph2,
                     char *err, size_t cap) {
    if (!p || !kind || !model_arg) {
        snprintf(err, cap, "%s: no model", kind ? kind : "pipeline");
        return -1;
    }
    memset(p, 0, sizeof *p);

    model_root_dir(model_arg, p->root, sizeof p->root);
    char mpath[PIPELINE_PATH];
    const char *mfp = model_manifest_path(model_arg, env_manifest,
                                          mpath, sizeof mpath);
    char merr[256];
    if (manifest_load(&p->mf, mfp, merr, sizeof merr) < 0) {
        snprintf(err, cap, "%s", merr);
        manifest_free(&p->mf);
        return -1;
    }
    if (model_check_manifest(mfp, &p->mf, kind, err, cap) < 0) {
        manifest_free(&p->mf);
        return -1;
    }

    if (model_is_dir(model_arg)) {
        const char *graph = manifest_get(&p->mf, "graph");
        if (graph && *graph) {
            model_side_path(p->root, graph, p->graph, sizeof p->graph);
        } else {
            char cand[PIPELINE_PATH];
            model_side_path(p->root, default_graph, cand, sizeof cand);
            if (model_exists(cand) || !default_graph2) {
                snprintf(p->graph, sizeof p->graph, "%s", cand);
            } else {
                model_side_path(p->root, default_graph2, p->graph,
                                sizeof p->graph);
            }
        }
    } else {
        snprintf(p->graph, sizeof p->graph, "%s", model_arg);
    }

    if (!model_exists(p->graph)) {
        snprintf(err, cap, "%s: no model at %s", kind, p->graph);
        manifest_free(&p->mf);
        return -1;
    }
    return 0;
}

int pipeline_resolve_kind(OnnxPipeline *p, const char *kind,
                          const char *model_arg, char *err, size_t cap) {
    const KllmPipelineKind *k = kllm_pipeline_find(kind);
    if (!k) {
        if (p) memset(p, 0, sizeof *p);
        snprintf(err, cap, "unknown pipeline kind '%s'", kind ? kind : "");
        return -1;
    }
    return pipeline_resolve(p, kind, model_arg, k->env_manifest,
                            k->default_file, k->alt_file, err, cap);
}

int pipeline_open(OnnxPipeline *p, const char *env_offload, const char *tag,
                  char *err, size_t cap) {
    p->model = onnx_load(p->graph, err, cap);
    if (!p->model) return -1;
    p->exec = ox_create(p->model, err, cap);
    if (!p->exec) {
        onnx_free(p->model);
        p->model = NULL;
        return -1;
    }
    if (env_offload && ox_select_backend(p->exec, env_offload, tag, err, cap)) {
        ox_free(p->exec);
        onnx_free(p->model);
        p->exec = NULL;
        p->model = NULL;
        return -1;
    }
    ox_track_peak(p->exec, 1);
    p->dev_base = og_dev_bytes();
    return 0;
}

int pipeline_open_kind(OnnxPipeline *p, const char *kind,
                       char *err, size_t cap) {
    const KllmPipelineKind *k = kllm_pipeline_find(kind);
    if (!k) {
        snprintf(err, cap, "unknown pipeline kind '%s'", kind ? kind : "");
        return -1;
    }
    return pipeline_open(p, k->env_backend, k->tag, err, cap);
}

int pipeline_open_cpu(OnnxPipeline *p, char *err, size_t cap) {
    p->model = onnx_load(p->graph, err, cap);
    if (!p->model) return -1;
    p->exec = ox_create_cpu(p->model, err, cap);
    if (!p->exec) {
        onnx_free(p->model);
        p->model = NULL;
        return -1;
    }
    ox_track_peak(p->exec, 1);
    p->dev_base = og_dev_bytes();
    return 0;
}

void pipeline_close(OnnxPipeline *p) {
    if (!p) return;
    if (p->exec) ox_free(p->exec);
    if (p->model) onnx_free(p->model);
    manifest_free(&p->mf);
    memset(p, 0, sizeof *p);
}
