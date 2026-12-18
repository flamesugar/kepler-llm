// gpu_driver.h — the CUDA driver entry points as a table.
//
// gpu.c loads libcuda.so.1 into a GpuDriver and calls through it. Keeping
// the symbols in one struct makes the driver boundary explicit and lets
// tests feed a fake driver into gpu_caps_from_driver() without a GPU or
// the CUDA toolkit. Only the driver API is covered here; the engine-level
// kl_backend (modules, launches, graphs) is the next step.
#ifndef GPU_DRIVER_H
#define GPU_DRIVER_H

#include <stddef.h>

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st   *CUcontext;
typedef struct CUmod_st   *CUmodule;
typedef struct CUfunc_st  *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphexec_st *CUgraphExec;
typedef unsigned long long CUdeviceptr;

typedef struct GpuDriver {
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGet)(CUdevice*, int);
    CUresult (*cuCtxCreate)(CUcontext*, unsigned, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxSetSharedMemConfig)(int);   // optional (CUDA 4+)
    CUresult (*cuModuleLoadData)(CUmodule*, const void*);
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned, void*, void**, void**);
    CUresult (*cuCtxSynchronize)(void);
    int (*cuFuncGetAttribute)(int*, int, CUfunction);
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*cuMemGetInfo)(size_t*, size_t*);
    CUresult (*cuDeviceGetName)(char*, int, CUdevice);
    CUresult (*cuDeviceGetCount)(int*);
    CUresult (*cuDeviceTotalMem)(size_t*, CUdevice);
    CUresult (*cuDriverGetVersion)(int*);
    CUresult (*cuStreamCreate)(CUstream*, unsigned);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, void*, unsigned);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
    CUresult (*cuMemAllocHost)(void **, size_t);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (*cuStreamBeginCapture)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*);
    CUresult (*cuGraphInstantiate)(CUgraphExec*, CUgraph, void*, void*, size_t);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuEventCreate)(void**, unsigned);
    CUresult (*cuEventRecord)(void*, CUstream);
    CUresult (*cuEventSynchronize)(void*);
    CUresult (*cuEventElapsedTime)(float*, void*, void*);
    CUresult (*cuEventDestroy)(void*);
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
} GpuDriver;

#endif // GPU_DRIVER_H
