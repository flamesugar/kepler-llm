"""Tiled GEMM for quantized weights.

One block computes a BM x BN output tile: BN tokens against BM weight rows.
Both operands live in shared memory.  Weights are dequantised once per K=32
chunk into shared memory in two BK_S=16 halves and reused by all BN columns;
splitting the shared-memory tile to 16 K-steps halves SMEM from 17,920 B to
9,472 B while keeping 16-byte + bank-conflict-free +4 padding, doubling
Kepler sm_30 occupancy from 2 to 4 blocks/SMX (512 -> 1024 threads/SMX).

Each thread owns a TM x TN micro-tile (4x4).  Format modules provide
`emit_global`, `emit_store_lo`, and `emit_store_hi` (or legacy `emit_store`).
"""

import hashlib
import os
import sys

from .ptx import Emitter

try:
    from arch import ptx_version
except ImportError:  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arch import ptx_version

BM = 64          # weight rows per block
BN = 64          # tokens per block
BK = 32          # K values per quant chunk (global load unit)
BK_S = 16        # K values staged in SMEM per compute sub-stage
TM = 4           # rows per thread
TN = 4           # columns per thread
THREADS = 256
# +4 padding keeps 16-byte alignment for v4 and avoids 8-byte SMEM bank conflicts.
WPAD = BK_S + 4  # 20 floats
XPAD = BN + 4    # 68 floats

SMEM_W = BM * WPAD * 4   # 5,120 B
SMEM_X = BK_S * XPAD * 4 # 4,352 B (total 9,472 B -> 4 blocks/SMX on sm_30)


def emit(fmt, out_path, sm):
    e = Emitter()
    e(f".version {ptx_version(sm)}")
    e(f".target sm_{sm}")
    e(".address_size 64")
    e("")
    e(f"// kepler-llm gemm_tile  fmt={fmt.NAME}  {BM}x{BN}x{BK} (smem_bk={BK_S})")
    e(f"// gen_sha={hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:16]}")
    e(f".shared .align 16 .b8 xs[{SMEM_W + SMEM_X}];")
    e(".visible .entry gemv(")
    e("    .param .u64 s_ptr,")
    e("    .param .u64 mn_ptr,")
    e("    .param .u64 q_ptr,")
    e("    .param .u64 x_ptr,")
    e("    .param .u64 y_ptr,")
    e("    .param .u32 m,")
    e("    .param .u32 k")
    e(")")
    e("{")
    e("    .reg .u32 %r<48>;")
    e("    .reg .u64 %rd<16>;")
    e("    .reg .f32 %f<64>;")
    e("    .reg .b16 %h<4>;")
    e("    .reg .pred %p<10>;")
    e("")
    # thread / block coordinates
    e("    mov.u32 %r0, %ctaid.x;")
    e("    mov.u32 %r1, %tid.x;")
    e("    shr.u32 %r2, %r1, 4;")             # ti: 0..15
    e("    and.b32 %r3, %r1, 15;")            # tj: 0..15
    e("    shl.b32 %r2, %r2, 2;")             # ti*TM
    e(f"    mad.lo.u32 %r4, %r0, {BM}, %r2;")  # row_base = block*BM + ti*TM
    e(f"    mul.lo.u32 %r5, %r3, {TN};")      # col_base
    e("    ld.param.u32 %r6, [m];")
    e("    ld.param.u32 %r7, [k];")
    e("    add.s32 %r24, %r6, -1;")           # clamp limit
    # dequant role: absolute row, local row, 8-weight group
    e("    shr.u32 %r12, %r1, 2;")            # row_local 0..63
    e("    and.b32 %r9, %r1, 3;")             # group 0..3
    e(f"    mad.lo.u32 %r8, %r0, {BM}, %r12;")
    e("    min.u32 %r8, %r8, %r24;")          # keep loads in range
    e("    shr.u32 %r10, %r7, 5;")            # nb = K/32
    e("    shr.u32 %r15, %r9, 1;")            # group >= 2 (for q5k/q6k)
    e("    setp.eq.u32 %p5, %r15, 0;")        # p5: group in lo half (0,1)
    e("    setp.ne.u32 %p6, %r15, 0;")        # p6: group in hi half (2,3)
    e("")
    e("    ld.param.u64 %rd1, [q_ptr];")
    e("    ld.param.u64 %rd2, [s_ptr];")
    e("    ld.param.u64 %rd7, [mn_ptr];")
    e("    ld.param.u64 %rd3, [x_ptr];")
    e("    ld.param.u64 %rd4, [y_ptr];")
    e("    mov.u32 %r30, %ctaid.y;")
    e("    shl.b32 %r30, %r30, 6;")
    e("    mul.wide.u32 %rd12, %r30, %r7;")
    e("    shl.b64 %rd12, %rd12, 2;")
    e("    add.s64 %rd3, %rd3, %rd12;")
    e("    mul.wide.u32 %rd12, %r30, %r6;")
    e("    shl.b64 %rd12, %rd12, 2;")
    e("    add.s64 %rd4, %rd4, %rd12;")
    e("    mov.u32 %r20, xs;")
    e(f"    add.u32 %r21, %r20, {SMEM_W};")
    e(f"    mad.lo.u32 %r22, %r12, {WPAD * 4}, %r20;")
    e(f"    mad.lo.u32 %r40, %r2, {WPAD * 4}, %r20;")
    e("    shl.b32 %r23, %r5, 2;")
    e("    add.u32 %r41, %r21, %r23;")             # x tile base for this thread's cols
    if fmt.NAME in ("q5k", "q6k"):
        e("    and.b32 %r36, %r9, 1;")             # group within 16-value half (0..1)
        e("    shl.b32 %r36, %r36, 5;")            # *8 floats = *32 bytes
        e("    shl.b32 %r37, %r9, 3;")             # group*8 bytes in q
    else:
        e("    shl.b32 %r36, %r9, 4;")             # group*4 floats = group*16 bytes
        e("    shl.b32 %r37, %r9, 2;")             # group*4 bytes in q
    e("    add.u32 %r36, %r22, %r36;")
    # Precompute X loader coordinates: 256T = 64 cols x 4 k-groups (1 v4 global load per BK_S=16 half)
    e("    shr.u32 %r27, %r1, 2;")                 # col = tid / 4 (0..63)
    e("    and.b32 %r28, %r1, 3;")
    e("    shl.b32 %r28, %r28, 2;")                # k_off = 0,4,8,12
    e(f"    mad.lo.u32 %r42, %r28, {XPAD}, %r27;")
    e("    shl.b32 %r42, %r42, 2;")
    e("    add.u32 %r42, %r21, %r42;")
    e("    mad.lo.u32 %r43, %r27, %r7, %r28;")
    e("")
    for i in range(TM):
        for j in range(TN):
            e(f"    mov.f32 %f{i * TN + j}, 0f00000000;")
    e("")
    e("    mov.u32 %r14, 0;")                 # k0 (always multiple of 32)
    e("    shr.u32 %r13, %r7, 5;")            # chunk count = K / 32

    # Prologue: load chunk 0 (W + X_lo) and stage lo half into SMEM
    _emit_w_global(e, fmt)
    _emit_x_global(e, 0)
    fmt.emit_store_lo(e)
    _emit_x_store(e)
    e("    bar.sync 0;")
    e(f"    add.u32 %r14, %r14, {BK};")
    e("    add.s32 %r13, %r13, -1;")
    e("    setp.eq.u32 %p4, %r13, 0;")
    e("    @%p4 bra LAST_STAGE;")
    e("STAGE:")
    # Sub-stage 0 compute overlaps with current chunk's X_hi load (r14 already +32)
    _emit_x_global(e, -BK_S)
    _emit_compute(e)
    e("    bar.sync 0;")
    fmt.emit_store_hi(e)
    _emit_x_store(e)
    e("    bar.sync 0;")
    # Sub-stage 1 compute overlaps with next chunk's W + X_lo load
    _emit_w_global(e, fmt)
    _emit_x_global(e, 0)
    _emit_compute(e)
    e("    bar.sync 0;")
    fmt.emit_store_lo(e)
    _emit_x_store(e)
    e("    bar.sync 0;")
    e(f"    add.u32 %r14, %r14, {BK};")
    e("    add.s32 %r13, %r13, -1;")
    e("    setp.ne.u32 %p3, %r13, 0;")
    e("    @%p3 bra STAGE;")
    e("LAST_STAGE:")
    _emit_x_global(e, -BK_S)
    _emit_compute(e)
    e("    bar.sync 0;")
    fmt.emit_store_hi(e)
    _emit_x_store(e)
    e("    bar.sync 0;")
    _emit_compute(e)
    e("    bar.sync 0;")
    _emit_store(e)
    e("    ret;")
    e("}")
    open(out_path, "w").write(e.text())
    return out_path


def _emit_w_global(e, fmt):
    e("    shr.u32 %r11, %r14, 5;")
    e("    mad.lo.u32 %r11, %r8, %r10, %r11;")
    fmt.emit_global(e)


def _emit_x_global(e, koff):
    """Issue one v4 global load per thread for BK_S x BN activations (k-contiguous)."""
    if koff:
        e(f"    add.u32 %r29, %r43, %r14;")
        e(f"    add.u32 %r29, %r29, {koff};")
    else:
        e("    add.u32 %r29, %r43, %r14;")
    e("    shl.b32 %r29, %r29, 2;")
    e("    cvt.u64.u32 %rd8, %r29;")
    e("    add.s64 %rd8, %rd3, %rd8;")
    e("    ld.global.v4.f32 {%f48, %f49, %f50, %f51}, [%rd8];")


def _emit_x_store(e):
    for q in range(4):
        e(f"    st.shared.f32 [%r42+{q * XPAD * 4}], %f{48 + q};")


def _emit_compute(e):
    """TM x TN micro-tile, four K steps at a time via ld.shared.v4.f32."""
    for kb in range(0, BK_S, 4):
        for i in range(TM):
            r = [16 + i * 4 + q for q in range(4)]
            e(f"    ld.shared.v4.f32 {{%f{r[0]}, %f{r[1]}, %f{r[2]}, %f{r[3]}}}, "
              f"[%r40+{i * WPAD * 4 + kb * 4}];")
        for kk in range(4):
            rx = [32 + kk * 4 + q for q in range(4)]
            e(f"    ld.shared.v4.f32 {{%f{rx[0]}, %f{rx[1]}, %f{rx[2]}, %f{rx[3]}}}, "
              f"[%r41+{(kb + kk) * XPAD * 4}];")
        for kk in range(4):
            for i in range(TM):
                for j in range(TN):
                    acc = i * TN + j
                    e(f"    fma.rn.f32 %f{acc}, %f{16 + i * 4 + kk}, "
                      f"%f{32 + kk * 4 + j}, %f{acc};")


def _emit_store(e):
    for i in range(TM):
        e(f"    add.u32 %r30, %r4, {i};")
        e("    setp.ge.u32 %p2, %r30, %r6;")
        for j in range(TN):
            e(f"    add.u32 %r31, %r5, {j};")
            e("    mad.lo.u32 %r32, %r31, %r6, %r30;")
            e("    shl.b32 %r32, %r32, 2;")
            e("    cvt.u64.u32 %rd6, %r32;")
            e("    add.s64 %rd6, %rd4, %rd6;")
            e(f"    @!%p2 st.global.f32 [%rd6], %f{i * TN + j};")
