// gguf.h — minimal GGUF v3 reader (metadata + tensor table).
#ifndef GGUF_H
#define GGUF_H
#include <stdint.h>
#include <stddef.h>

typedef struct {
    char     name[128];
    uint32_t nd;
    uint64_t dims[4];
    uint32_t type;
    uint64_t off;
} GgufTensor;

typedef struct {
    char     key[96];
    uint32_t type;
    union { uint64_t u; int64_t i; double f; char *s; } v;
    uint32_t  arr_type;
    uint64_t  arr_n;
    uint32_t *arr_u32;
    float    *arr_f32;
    char    **arr_str;
} GgufKV;

typedef struct {
    uint8_t    *data;
    size_t      size;
    int         mmapped;      // 1 = data is an mmap, not a malloc
    uint64_t    n_tensors;
    GgufTensor *tensors;
    uint64_t    data_start;
    uint64_t    align;
    int         n_kv;
    GgufKV     *kv;
    char        err[192];     // why gguf_open() failed, NUL-terminated
} GgufFile;

int   gguf_open(GgufFile *g, const char *path);
// Human-readable reason for the last failed gguf_open() ("" if it did not
// fail). The message survives the gguf_close() inside the failure path.
const char *gguf_error(const GgufFile *g);
void  gguf_close(GgufFile *g);
GgufTensor *gguf_find(GgufFile *g, const char *name);
const uint8_t *gguf_tensor_data(const GgufFile *g, const GgufTensor *t);
// Range of the read-only file mapping (NULL when the file was read instead)
// and the offset of the tensor data section inside it.
const void *gguf_last_mapping(size_t *len);
uint64_t gguf_data_start(const GgufFile *g);

GgufKV *gguf_kv(GgufFile *g, const char *key);
int gguf_u32(GgufFile *g, const char *key, uint32_t *out);
int gguf_f32(GgufFile *g, const char *key, float *out);
const char *gguf_str(GgufFile *g, const char *key);
uint32_t *gguf_arr_u32(GgufFile *g, const char *key, uint64_t *n);

#endif
