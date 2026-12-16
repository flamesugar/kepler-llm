"""Python bindings for libkepler (ctypes, no extension module).

    from kepler import Model, device_count, device_info

    with Model("model.gguf") as m:
        with m.session(n_ctx=512) as s:
            print(s.generate("Hello", max_tokens=32))

The library is looked up in $KEPLER_LIB, then next to this package
(../lib/libkepler.so in a build tree), then via ctypes.util.find_library.
Only the public kl_* API is used, so an installed libkepler works as is.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
from typing import List, Optional, Sequence

__all__ = [
    "KeplError", "Error", "Model", "Session", "DeviceInfo", "DeviceCaps",
    "SampleParams", "device_count", "device_info", "device_caps", "version",
    "api_version", "load_library", "sample_params",
]

KL_OK = 0
KL_EINVAL = 1
KL_ENOENT = 2
KL_ENOMEM = 3
KL_EGPU = 4
KL_EIO = 5
KL_ECTX = 6
KL_EUNSUPPORTED = 7
KL_ECANCELED = 8
KL_ETIMEDOUT = 9


class KeplError(Exception):
    """An error returned by libkepler; `status` is the KL_* code."""

    def __init__(self, message: str, status: int = -1):
        super().__init__(message)
        self.status = status


class _KlError(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int), ("msg", ctypes.c_char * 256)]


class _KlDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_int),
        ("sm", ctypes.c_int),
        ("n_sm", ctypes.c_int),
        ("has_graphs", ctypes.c_int),
        ("name", ctypes.c_char * 128),
        ("vram_total", ctypes.c_ulonglong),
        ("vram_free", ctypes.c_ulonglong),
    ]


class _KlCaps(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_int),
        ("sm", ctypes.c_int),
        ("n_sm", ctypes.c_int),
        ("has_graph", ctypes.c_int),
        ("has_fp16", ctypes.c_int),
        ("has_dp4a", ctypes.c_int),
        ("unified_addr", ctypes.c_int),
        ("max_threads", ctypes.c_int),
        ("shared_mem", ctypes.c_int),
        ("driver_version", ctypes.c_int),
        ("vram_total", ctypes.c_ulonglong),
        ("vram_free", ctypes.c_ulonglong),
        ("bandwidth", ctypes.c_ulonglong),
        ("name", ctypes.c_char * 128),
    ]


class DeviceCaps:
    """Scheduler-facing capabilities from kl_device_caps()."""

    def __init__(self, raw: _KlCaps):
        self.index = raw.index
        self.name = raw.name.decode(errors="replace")
        self.sm = raw.sm
        self.n_sm = raw.n_sm
        self.has_graph = bool(raw.has_graph)
        self.has_fp16 = bool(raw.has_fp16)
        self.has_dp4a = bool(raw.has_dp4a)
        self.unified_addr = bool(raw.unified_addr)
        self.max_threads = raw.max_threads
        self.shared_mem = raw.shared_mem
        self.driver_version = raw.driver_version
        self.vram_total = raw.vram_total
        self.vram_free = raw.vram_free
        self.bandwidth = raw.bandwidth

    @property
    def bandwidth_gbs(self) -> float:
        return self.bandwidth / 1e9

    def __repr__(self) -> str:
        return (f"DeviceCaps(index={self.index}, name={self.name!r}, sm={self.sm}, "
                f"n_sm={self.n_sm}, vram={self.vram_total >> 20}MB, "
                f"bandwidth={self.bandwidth_gbs:.0f}GB/s)")


class DeviceInfo:
    """One CUDA device as reported by kl_device_query()."""

    def __init__(self, raw: _KlDeviceInfo):
        self.index = raw.index
        self.name = raw.name.decode(errors="replace")
        self.sm = raw.sm
        self.n_sm = raw.n_sm
        self.has_graphs = bool(raw.has_graphs)
        self.vram_total = raw.vram_total
        self.vram_free = raw.vram_free

    def __repr__(self) -> str:
        return (f"DeviceInfo(index={self.index}, name={self.name!r}, sm={self.sm}, "
                f"n_sm={self.n_sm}, vram={self.vram_total >> 20}MB)")


class _KlModelOpts(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("use_gpu", ctypes.c_int),
        ("n_gpu_layers", ctypes.c_int),
        ("n_ctx", ctypes.c_int),
    ]


class _KlSessionOpts(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("n_ctx", ctypes.c_int),
        ("n_threads", ctypes.c_int),
        ("kv_k", ctypes.c_int),
        ("kv_v", ctypes.c_int),
    ]


class _SampleParams(ctypes.Structure):
    _fields_ = [
        ("temp", ctypes.c_float),
        ("top_k", ctypes.c_int),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("repeat_last", ctypes.c_int),
        ("bias_ids", ctypes.POINTER(ctypes.c_int)),
        ("bias_vals", ctypes.POINTER(ctypes.c_float)),
        ("n_bias", ctypes.c_int),
        ("seed", ctypes.c_ulonglong),
    ]


Error = KeplError            # common spelling for callers
SampleParams = _SampleParams

_lib: Optional[ctypes.CDLL] = None


def sample_params(**overrides) -> _SampleParams:
    """Default sampler parameters with keyword overrides (temp, top_k, ...)."""
    p = _SampleParams()
    load_library().sp_defaults(ctypes.byref(p))
    for key, value in overrides.items():
        if not hasattr(p, key):
            raise KeplError(f"unknown sampler parameter {key!r}")
        setattr(p, key, value)
    return p


def load_library(path: Optional[str] = None) -> ctypes.CDLL:
    """Load libkepler once and declare the signatures used here."""
    global _lib
    if _lib is not None and path is None:
        return _lib

    candidates = [path, os.environ.get("KEPLER_LIB")]
    here = os.path.dirname(os.path.abspath(__file__))
    candidates += [
        os.path.join(here, "..", "..", "lib", "libkepler.so"),
        os.path.join(here, "..", "libkepler.so"),
    ]
    found = ctypes.util.find_library("kepler")
    if found:
        candidates.append(found)

    last: Optional[OSError] = None
    for cand in candidates:
        if not cand:
            continue
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError as exc:
            last = exc
    else:
        raise KeplError("cannot load libkepler (set KEPLER_LIB)") from last

    lib.kepler_version.restype = ctypes.c_char_p
    lib.kepler_api_version.restype = ctypes.c_int

    lib.kl_device_count.restype = ctypes.c_int
    lib.kl_device_query.argtypes = [ctypes.c_int, ctypes.POINTER(_KlDeviceInfo),
                                   ctypes.POINTER(_KlError)]
    lib.kl_device_query.restype = ctypes.c_int
    lib.kl_device_caps.argtypes = [ctypes.c_int, ctypes.POINTER(_KlCaps),
                                   ctypes.POINTER(_KlError)]
    lib.kl_device_caps.restype = ctypes.c_int

    lib.kl_model_opts_default.argtypes = [ctypes.POINTER(_KlModelOpts)]
    lib.kl_session_opts_default.argtypes = [ctypes.POINTER(_KlSessionOpts)]
    lib.kl_model_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(_KlModelOpts),
                                  ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.POINTER(_KlError)]
    lib.kl_model_load.restype = ctypes.c_int
    lib.kl_model_unref.argtypes = [ctypes.c_void_p]
    lib.kl_model_n_layer.argtypes = [ctypes.c_void_p]
    lib.kl_model_n_layer.restype = ctypes.c_int
    lib.kl_model_n_ctx.argtypes = [ctypes.c_void_p]
    lib.kl_model_n_ctx.restype = ctypes.c_int
    lib.kl_model_n_vocab.argtypes = [ctypes.c_void_p]
    lib.kl_model_n_vocab.restype = ctypes.c_int
    lib.kl_model_on_gpu.argtypes = [ctypes.c_void_p]
    lib.kl_model_on_gpu.restype = ctypes.c_int

    lib.kl_session_new.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KlSessionOpts),
                                   ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(_KlError)]
    lib.kl_session_new.restype = ctypes.c_int
    lib.kl_session_free.argtypes = [ctypes.c_void_p]
    lib.kl_session_reset.argtypes = [ctypes.c_void_p]
    lib.kl_session_reset.restype = ctypes.c_int
    lib.kl_session_n_ctx.argtypes = [ctypes.c_void_p]
    lib.kl_session_n_ctx.restype = ctypes.c_int
    lib.kl_session_pos.argtypes = [ctypes.c_void_p]
    lib.kl_session_pos.restype = ctypes.c_int
    lib.kl_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                              ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                              ctypes.POINTER(ctypes.c_int)]
    lib.kl_encode.restype = ctypes.c_int
    lib.kl_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    lib.kl_prefill.restype = ctypes.c_int
    lib.kl_feed.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kl_feed.restype = ctypes.c_int
    lib.kl_sample.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SampleParams),
                              ctypes.POINTER(ctypes.c_int)]
    lib.kl_sample.restype = ctypes.c_int
    lib.sp_defaults.argtypes = [ctypes.POINTER(_SampleParams)]
    lib.kl_generate.restype = ctypes.c_int
    lib.kl_session_cancel.argtypes = [ctypes.c_void_p]
    lib.kl_session_cancel.restype = None
    lib.kl_session_set_timeout.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kl_session_set_timeout.restype = None
    lib.kl_session_backend.argtypes = [ctypes.c_void_p]
    lib.kl_session_backend.restype = ctypes.c_char_p

    _lib = lib
    return lib


def _check(lib, rc: int, err: _KlError, what: str) -> None:
    if rc != KL_OK:
        msg = err.msg.decode(errors="replace") if err.msg else "unknown error"
        raise KeplError(f"{what}: {msg}", rc)


def version() -> str:
    return load_library().kepler_version().decode()


def api_version() -> int:
    return int(load_library().kepler_api_version())


def device_count() -> int:
    return int(load_library().kl_device_count())


def device_info(index: int = 0) -> DeviceInfo:
    lib = load_library()
    err = _KlError()
    raw = _KlDeviceInfo()
    _check(lib, lib.kl_device_query(index, ctypes.byref(raw), ctypes.byref(err)),
           err, f"device {index}")
    return DeviceInfo(raw)


def device_caps(index: int = 0) -> DeviceCaps:
    lib = load_library()
    err = _KlError()
    raw = _KlCaps()
    _check(lib, lib.kl_device_caps(index, ctypes.byref(raw), ctypes.byref(err)),
           err, f"device caps {index}")
    return DeviceCaps(raw)


class Model:
    """A loaded model (weights + tokenizer), shared by its sessions."""

    def __init__(self, path: str, use_gpu: bool = True,
                 n_gpu_layers: int = -1, n_ctx: int = 0):
        lib = load_library()
        opts = _KlModelOpts()
        lib.kl_model_opts_default(ctypes.byref(opts))
        opts.use_gpu = 1 if use_gpu else 0
        opts.n_gpu_layers = n_gpu_layers
        opts.n_ctx = n_ctx
        err = _KlError()
        handle = ctypes.c_void_p()
        _check(lib, lib.kl_model_load(os.fsencode(path), ctypes.byref(opts),
                                      ctypes.byref(handle), ctypes.byref(err)),
               err, f"load {path}")
        self._handle = handle
        self.path = path

    def _alive(self) -> ctypes.c_void_p:
        if not self._handle:
            raise KeplError("model is closed")
        return self._handle

    @property
    def n_layer(self) -> int:
        return int(load_library().kl_model_n_layer(self._alive()))

    @property
    def n_ctx(self) -> int:
        return int(load_library().kl_model_n_ctx(self._alive()))

    @property
    def n_vocab(self) -> int:
        return int(load_library().kl_model_n_vocab(self._alive()))

    @property
    def on_gpu(self) -> bool:
        return bool(load_library().kl_model_on_gpu(self._alive()))

    def session(self, n_ctx: int = 0) -> "Session":
        return Session(self, n_ctx)

    def close(self) -> None:
        if self._handle:
            load_library().kl_model_unref(self._handle)
            self._handle = None

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Model({self.path!r}, layers={self.n_layer}, gpu={self.on_gpu})"


class Session:
    """One KV cache + history over a Model. Not thread-safe."""

    def __init__(self, model: Model, n_ctx: int = 0):
        lib = load_library()
        opts = _KlSessionOpts()
        lib.kl_session_opts_default(ctypes.byref(opts))
        opts.n_ctx = n_ctx
        err = _KlError()
        handle = ctypes.c_void_p()
        _check(lib, lib.kl_session_new(model._handle, ctypes.byref(opts),
                                       ctypes.byref(handle), ctypes.byref(err)),
               err, "open session")
        self._handle = handle
        self.model = model

    def _alive(self) -> ctypes.c_void_p:
        if not self._handle:
            raise KeplError("session is closed")
        return self._handle

    @property
    def n_ctx(self) -> int:
        return int(load_library().kl_session_n_ctx(self._alive()))

    @property
    def pos(self) -> int:
        return int(load_library().kl_session_pos(self._alive()))

    def reset(self) -> None:
        lib = load_library()
        _check(lib, lib.kl_session_reset(self._alive()), _KlError(), "reset")

    def encode(self, text: str) -> List[int]:
        lib = load_library()
        data = text.encode()
        cap = max(256, len(data) * 2 + 64)
        while True:
            buf = (ctypes.c_int * cap)()
            n = ctypes.c_int(0)
            rc = lib.kl_encode(self._alive(), data, buf, cap, ctypes.byref(n))
            if rc == KL_OK:
                return list(buf[:n.value])
            if rc != KL_ECTX or cap > 1 << 24:
                raise KeplError(f"encode failed ({rc})", rc)
            cap *= 2

    def prefill(self, ids: Sequence[int]) -> None:
        lib = load_library()
        arr = (ctypes.c_int * len(ids))(*ids)
        _check(lib, lib.kl_prefill(self._alive(), arr, len(ids)), _KlError(), "prefill")

    def feed(self, token: int) -> None:
        lib = load_library()
        _check(lib, lib.kl_feed(self._alive(), int(token)), _KlError(), "feed")

    def sample(self, params: Optional[_SampleParams] = None) -> int:
        lib = load_library()
        p = params or self.default_params()
        if params is None:
            lib.sp_defaults(ctypes.byref(p))
        out = ctypes.c_int(-1)
        _check(lib, lib.kl_sample(self._alive(), ctypes.byref(p), ctypes.byref(out)),
               _KlError(), "sample")
        return int(out.value)

    @staticmethod
    def default_params(**overrides) -> _SampleParams:
        return sample_params(**overrides)

    def generate(self, prompt: str, max_tokens: int = 128,
                 params: Optional[_SampleParams] = None) -> str:
        """Prefill `prompt` and stream decoded bytes until max_tokens/EOS."""
        lib = load_library()
        ids = self.encode(prompt)
        self.reset()

        p = params or self.default_params()
        chunks: List[bytes] = []
        emitted = [0]

        CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                              ctypes.c_char_p, ctypes.c_int)

        def on_token(_ud, _id, piece, stop_flag):
            if piece:
                chunks.append(piece)
                emitted[0] += 1
            return 1 if (stop_flag or emitted[0] >= max_tokens) else 0

        cb = CB(on_token)
        # kl_generate does the prefill itself and runs until EOS or our
        # callback returns non-zero.
        rc = lib.kl_generate(self._alive(), (ctypes.c_int * len(ids))(*ids), len(ids),
                             ctypes.byref(p), cb, None)
        if rc != KL_OK:
            raise KeplError(f"generate failed ({rc})", rc)
        return b"".join(chunks).decode(errors="replace")

    @property
    def backend(self) -> str:
        """Compute backend in use: "cpu", "cuda" or "hybrid"."""
        if not self._handle:
            return "none"
        return load_library().kl_session_backend(self._handle).decode()

    def cancel(self) -> None:
        """Ask a running generate() to stop after the current token.
        Safe to call from another thread; the flag clears on the next generate."""
        if self._handle:
            load_library().kl_session_cancel(self._handle)

    def set_timeout(self, timeout_ms: int) -> None:
        """Abort generate() with KL_ETIMEDOUT after timeout_ms (0 disables)."""
        if self._handle:
            load_library().kl_session_set_timeout(self._handle, int(timeout_ms))

    def close(self) -> None:
        if self._handle:
            load_library().kl_session_free(self._handle)
            self._handle = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
