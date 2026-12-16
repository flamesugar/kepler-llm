// kl_backend.h — the compute backend of a session.
//
// A session runs its forward pass through one of three implementations:
//   cpu    — forward_cpu.c only (no GPU weights);
//   cuda   — all layers resident on the GPU;
//   hybrid — CPU prefix + GPU suffix (partial offload).
// The ops are opaque on purpose: callers only pick/report a backend, the
// runtime owns the actual function table. This is the seam the plan calls
// kl_backend; the raw CUDA calls below it live behind GpuDriver.
#ifndef KL_BACKEND_H
#define KL_BACKEND_H

typedef struct KlBackend KlBackend;

// Pick the backend for a session. has_gpu says the model uploaded weights;
// il0 > 0 means the first il0 layers stay on the CPU.
const KlBackend *kl_backend_for(int has_gpu, int il0);

// "cpu", "cuda" or "hybrid"; "none" for a NULL table.
const char *kl_backend_name(const KlBackend *b);

#endif // KL_BACKEND_H
