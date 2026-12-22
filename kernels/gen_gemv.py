#!/usr/bin/env python3
"""Unified GEMV kernel generator for Kepler (sm_30) via libcuda + PTX.

    gen_gemv.py <fmt> <R> <W> <out.ptx> [sm]

fmt  : q4 | q4k | q5k | q6k | q8
R    : rows processed per warp (ILP)
W    : warps per block
sm   : PTX target, default 30 (Kepler). Use 35/50/61 on newer cards.

Kernel signature (identical for every format):

    gemv(.param .u64 s_ptr, .param .u64 mn_ptr, .param .u64 q_ptr,
         .param .u64 x_ptr, .param .u64 y_ptr, .param .u32 m, .param .u32 k)

Internal (repacked) layouts, produced by qfmt.c:

  q4  : s[M][k/32] f32, q[M][k/32][16] u8   byte j: lo = w[j], hi = w[j+16]; value = (nib - 8)
  q4k : s[M][k/32] f32, mn[M][k/32] f32, q[M][k/32][16] u8 ; value = s*nib - mn
  q5k : s[M][k/32] f32, mn[M][k/32] f32, q[M][k] u8 (0..31) ; value = s*q - mn
  q6k : s[M][k/16] f32, q[M][k] i8                          ; value = s*q
  q8  : s[M][k/32] f32, q[M][k] i8                          ; value = s*q

Lane mapping per loop iteration (one warp):

  q4/q4k : 256 values = 8 sub-blocks of 32. lane (br=l>>2, g=l&3) owns 8 weights:
           qs[br*16 + g*4 .. +3], each byte -> low w[32br+4g+i], high w[32br+4g+i+16]
  q5k/q8 : 128 values = 4 sub-blocks of 32. lane (br=l>>3, g=l&7) owns 4 weights in one u32
  q6k    : 128 values = 8 groups of 16.     lane (grp=l>>2, g=l&3) owns 4 weights in one u32

A row is reduced across the warp with shfl and stored by lane 0.
"""
import hashlib
import os
import re
import sys
from arch import ptx_version

FMT  = sys.argv[1]
R    = int(sys.argv[2])
W    = int(sys.argv[3])
OUT  = sys.argv[4]
SM   = sys.argv[5] if len(sys.argv) > 5 else os.environ.get("KLLM_SM", "30")
# Loop unroll depth: how many k-chunks one warp has in flight per iteration.
# 2 duplicates the body so the scheduler can overlap the next chunk's weight,
# scale and x loads with the current chunk's arithmetic.

CFG = {
    #          vals  wpl blocks has_min signed nib   unroll
    "q4":  dict(vals=256, wpl=8, blocks=8, has_min=False, signed=False, nib=True,  unroll=2),
    "q4k": dict(vals=256, wpl=8, blocks=8, has_min=True,  signed=False, nib=True,  unroll=6),
    "q5k": dict(vals=128, wpl=4, blocks=4, has_min=True,  signed=False, nib=False, unroll=4),
    "q6k": dict(vals=128, wpl=4, blocks=8, has_min=False, signed=True,  nib=False, unroll=4),
    "q8":  dict(vals=128, wpl=4, blocks=4, has_min=False, signed=True,  nib=False, unroll=4),
}[FMT]

UNROLL = int(os.environ.get("KLLM_UNROLL", str(CFG["unroll"])))

VAL    = CFG["vals"]
NB     = CFG["blocks"]
HASMIN = CFG["has_min"]
NIB    = CFG["nib"]
SIGNED = CFG["signed"]
NIBFMT = FMT in ("q4", "q4k")
# Q4_0 stores (nib - 8). Subtracting 8 from every nibble costs two integer ops
# per weight, and with one u32 holding 8 weights the kernel is issue-bound, not
# bandwidth-bound (measured 13.2 GB/s vs Q8_0's 22.0 on the same card). Fold the
# offset into a scalar term instead:  sum s*(n-8)*x = s*sum(n*x) - 8*s*sum(x).
# The x sum is shared by all R rows of the iteration, so the replacement is one
# extra FMA per row in place of eight subs.
NIB_OFFSET = FMT == "q4" and R == 4

# bytes per (row, block) of the fp16 scale record: q4k/q5k pack s and min into
# one u32 so the kernel does a single coalesced load per chunk.
SSC = 4 if HASMIN else 2
# SWAR nibble unpack for Q4/Q4_K (R <= 4): one u32 weight word holds 8 nibbles;
# two and/shr ops separate the low/high nibble lanes, then bfe.u32 extracts each
# byte's nibble with fewer integer ops per weight than per-nibble shifts/masks.
# Accumulation order matches the legacy body so greedy outputs stay bit-exact.
# Set KLLM_SWAR=0 to emit the legacy nibble unpack for A/B comparison.
SWAR = NIBFMT and R <= 4 and os.environ.get("KLLM_SWAR", "1") == "1"
# Pure-LOP + FP32 magic-bias zero-I2F unpack for Q8_0 / Q6_K / Q5_K / Q4_K.
# On Kepler (sm_30), each SMX has 192 FP32 + 160 LOP units but only 32
# shift/bfe/I2F units. Moving weight unpack off the slow pipe cuts Q8_0/Q6_K
# from 15 slow ops/u32 to 1 (shr 16), and Q5_K/Q4_K from 11 to 1, while
# staying 100% bit-exact for every integer weight value.
# Set KLLM_GEMV_LOP=0 to fall back to the legacy bfe/I2F path for A/B.
LOP_FAST = (
    FMT in ("q8", "q6k", "q5k", "q4k")
    and R <= 8
    and os.environ.get("KLLM_GEMV_LOP", "1") == "1"
)
# Hardware cvt.f32.f16 for scale decode (matches gemm_tile/ptx.py and gen_q4_soa.py,
# default 1: +8% on Q8_0 / +10% on Q4_K). Set KLLM_GEMV_CVTF16=0 to emit the
# software integer decode_half fallback if targeting an older driver.
USE_CVTF16 = os.environ.get("KLLM_GEMV_CVTF16", "1") == "1"
# Cache hint on the weight loads. Weights are streamed once per token and never
# re-read, so L1 is pure pollution; cg/cs let the L2 decide and keep L1 for x.
# Q4_K benefits from .lu (+4%: 12.0 -> 12.5 GB/s) because its weight stream is
# twice as long per token as Q6_K's and evicting it early frees L2 for x. Q6_K
# already sits at the DRAM ceiling and loses ~1 GB/s with the hint, so it and
# the other formats keep the default policy.
QMOD = os.environ.get("KLLM_QMOD", "lu" if FMT in ("q4k",) else "")
QMOD = ("." + QMOD) if QMOD else ""

L = []
e = L.append


_lh_labels = [0]


def decode_half(src, fdst):
    """Decode an fp16 bit pattern held in a u32 register into f32.

    Fast path (exp != 0) is 7 instructions: (h & 0x7fff) + 0x1c000 shifts the
    5-bit exponent by +112, which is exactly what f16->f32 needs; <<13 moves it
    into the f32 exponent field, and the sign goes to bit 31. The old
    branchless version decoded the subnormal case unconditionally on every
    scale load (22 instructions).

    Subnormals MUST be handled exactly: Q8_0 tensors with small weights (e.g.
    nextn.eh_proj, d ~ 1e-5) have up to half of their block scales below the
    fp16 normal range. Flushing them to zero silently zeroes whole blocks and
    only shows up as a small global error, not a crash. Subnormal value is
    mant * 2^-24, so it goes down a rare branch and the common path stays short.
    """
    _lh_labels[0] += 1
    sub = f"LSUB{_lh_labels[0]}"
    done = f"LDONE{_lh_labels[0]}"
    e(f"    and.b32 %r54, {src}, 0x7fff;")
    e("    setp.lt.u32 %p6, %r54, 0x400;")     # exp == 0 (also catches +-0)
    e(f"    @%p6 bra {sub};")
    e("    add.s32 %r57, %r54, 0x1c000;")
    e("    shl.b32 %r57, %r57, 13;")
    e(f"    and.b32 %r59, {src}, 0x8000;")
    e("    shl.b32 %r59, %r59, 16;")
    e("    or.b32 %r57, %r57, %r59;")
    e(f"    mov.b32 {fdst}, %r57;")
    e(f"    bra {done};")
    e(f"{sub}:")
    e(f"    and.b32 %r56, {src}, 0x3ff;")
    e(f"    and.b32 %r55, {src}, 0x8000;")
    e("    cvt.rn.f32.u32 %f127, %r56;")
    e("    mul.f32 %f127, %f127, 0f33800000;")  # 2^-24
    e("    setp.ne.u32 %p7, %r55, 0;")           # sign bit set => negative
    e("    neg.f32 %f125, %f127;")
    e("    @%p7 mov.f32 %f127, %f125;")
    e(f"    mov.f32 {fdst}, %f127;")
    e(f"{done}:")


def load_half(addr, fdst):
    """Load an fp16 scalar and decode it into an f32 register."""
    e(f"    ld.global.u16 %r53, [{addr}];")
    decode_half("%r53", fdst)


e(f".version {ptx_version(SM)}")
e(f".target sm_{SM}")
e(".address_size 64")
e("")
e(f"// kepler-llm gemv  fmt={FMT}  R={R}  W={W}")
e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")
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
e("    .reg .u32 %r<64>;")
e("    .reg .u64 %rd<128>;")
e("    .reg .f32 %f<128>;")
e("    .reg .pred %p<8>;")
e("")

# ---- grid / row selection ------------------------------------------------
e("    mov.u32 %r1, %ctaid.x;")
e("    mov.u32 %r2, %tid.x;")
e("    shr.u32 %r3, %r2, 5;")
e(f"    mad.lo.u32 %r4, %r1, {W}, %r3;")
e(f"    mul.lo.u32 %r4, %r4, {R};")
e("    ld.param.u32 %r5, [m];")
e("    ld.param.u32 %r7, [k];")
e("    setp.ge.u32 %p1, %r4, %r5;")
e("    @%p1 bra DONE;")
e("    and.b32 %r6, %r2, 31;")
e("")

# ---- lane decomposition --------------------------------------------------
if NIBFMT:
    e("    shr.u32 %r11, %r6, 2;")   # br  0..7
    e("    and.b32 %r10, %r6, 3;")   # g   0..3
    e("    shr.u32 %r9, %r7, 8;")   # k/256 iterations
elif FMT == "q6k":
    e("    shr.u32 %r11, %r6, 2;")   # grp 0..7
    e("    and.b32 %r10, %r6, 3;")   # g
    e("    shr.u32 %r9, %r7, 7;")
else:
    e("    shr.u32 %r11, %r6, 3;")   # br  0..3
    e("    and.b32 %r10, %r6, 7;")   # g   0..7
    e("    shr.u32 %r9, %r7, 7;")
e("")

# ---- row strides ---------------------------------------------------------
e("    // strides (bytes)")
if NIBFMT:
    e("    shr.u32 %r22, %r7, 5;")           # nb = k/32
    e("    mul.wide.u32 %rd30, %r22, 16;")   # q row stride
    e(f"    mul.wide.u32 %rd31, %r22, {SSC};")   # scale record row stride
    e("    // lane offset inside the first block of the row")
    e("    mul.wide.u32 %rd10, %r11, 16;")
    e("    mul.wide.u32 %rd11, %r10, 4;")
else:
    e("    mul.wide.u32 %rd30, %r7, 1;")     # q row stride = k bytes
    if FMT == "q6k":
        e("    shr.u32 %r22, %r7, 4;")       # nb16
    else:
        e("    shr.u32 %r22, %r7, 5;")       # nb
    e(f"    mul.wide.u32 %rd31, %r22, {SSC};")
    e("    // lane offset inside the first 128-value chunk")
    if FMT == "q6k":
        e("    mul.wide.u32 %rd10, %r11, 16;")   # grp * 16 bytes
    else:
        e("    mul.wide.u32 %rd10, %r11, 32;")   # br  * 32 bytes
    e("    mul.wide.u32 %rd11, %r10, 4;")       # g-th u32 inside the block (4 bytes)

# ---- base pointers -------------------------------------------------------
e("")
e("    ld.param.u64 %rd8, [q_ptr];")
e("    cvt.u64.u32 %rd9, %r4;")
e("    mul.lo.s64 %rd9, %rd9, %rd30;")
e("    add.s64 %rd8, %rd8, %rd9;")
if NIBFMT:
    e("    add.s64 %rd8, %rd8, %rd10;")
    e("    add.s64 %rd8, %rd8, %rd11;")
else:
    e("    add.s64 %rd8, %rd8, %rd10;")
    e("    add.s64 %rd8, %rd8, %rd11;")

e("    ld.param.u64 %rd12, [s_ptr];")
e("    cvt.u64.u32 %rd13, %r4;")
e("    mul.lo.s64 %rd13, %rd13, %rd31;")
e("    add.s64 %rd12, %rd12, %rd13;")
e(f"    mul.wide.u32 %rd15, %r11, {SSC};")
e("    add.s64 %rd12, %rd12, %rd15;")

e("    ld.param.u64 %rd20, [x_ptr];")
if NIBFMT:
    e("    mul.wide.u32 %rd21, %r11, 128;")   # br*32 floats
else:
    if FMT == "q6k":
        e("    mul.wide.u32 %rd21, %r11, 64;")  # grp*16 floats
    else:
        e("    mul.wide.u32 %rd21, %r11, 128;") # br*32 floats
e("    mul.wide.u32 %rd22, %r10, 16;")        # g*4 floats
e("    add.s64 %rd20, %rd20, %rd21;")
e("    add.s64 %rd20, %rd20, %rd22;")

# ---- per-row pointers ----------------------------------------------------
e("    // per-row pointers: q -> rd64+, s (scale+min record) -> rd80+")
for r in range(R):
    if r == 0:
        e("    mov.b64 %rd64, %rd8;")
        e("    mov.b64 %rd80, %rd12;")
    else:
        e(f"    mul.lo.s64 %rd29, %rd30, {r};")
        e(f"    add.s64 %rd{64 + r}, %rd8, %rd29;")
        e(f"    mul.lo.s64 %rd29, %rd31, {r};")
        e(f"    add.s64 %rd{80 + r}, %rd12, %rd29;")

MARK = len(L)   # end of prologue; SWAR path truncates back to here
for r in range(R):
    e(f"    mov.f32 %f{r}, 0f00000000;")
    if NIB_OFFSET:
        e(f"    mov.f32 %f{112 + r}, 0f00000000;")   # -8*s*sum(x) correction
    if HASMIN:
        e(f"    mov.f32 %f{72 + r}, 0f00000000;")
# Body of one loop iteration: x loads + one chunk of every row. Built once and
# emitted UNROLL times per loop pass, so each warp has several independent load
# streams in flight. Q4_K used to sit at ~11.9 GB/s of DRAM traffic while Q6_K
# reached 20.5 with the same DRAM ceiling, i.e. it was short on memory-level
# parallelism, not on bytes.
BODY = []
e = BODY.append
# ---- x loads -------------------------------------------------------------
if NIBFMT:
    e("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
    e("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd20+64];")
    if HASMIN:
        e("    add.f32 %f32, %f16, %f17;")
        e("    add.f32 %f33, %f18, %f19;")
        e("    add.f32 %f34, %f20, %f21;")
        e("    add.f32 %f35, %f22, %f23;")
        e("    add.f32 %f32, %f32, %f33;")
        e("    add.f32 %f34, %f34, %f35;")
        e("    add.f32 %f32, %f32, %f34;")
else:
    e("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
    if HASMIN:
        e("    add.f32 %f32, %f16, %f17;")
        e("    add.f32 %f33, %f18, %f19;")
        e("    add.f32 %f32, %f32, %f33;")

if NIB_OFFSET:
    # sum of the 8 x values this lane pairs with the 8 nibbles of one block
    e("    add.f32 %f26, %f16, %f17;")
    e("    add.f32 %f27, %f18, %f19;")
    e("    add.f32 %f26, %f26, %f27;")
    e("    add.f32 %f27, %f20, %f21;")
    e("    add.f32 %f28, %f22, %f23;")
    e("    add.f32 %f27, %f27, %f28;")
    e("    add.f32 %f26, %f26, %f27;")

# ---- per-row body --------------------------------------------------------
XB = [16, 17, 18, 19]
XH = [20, 21, 22, 23]
for r in range(R):
    sc, mn, ab, qw = f"%f{48 + r}", f"%f{56 + r}", f"%f{64 + r}", f"%r{12 + r}"
    acc = [f"%f{80 + r * 4 + b}" for b in range(4)]
    e(f"    // row {r}")
    e(f"    ld.global{QMOD}.u32 {qw}, [%rd{64 + r}];")
    if HASMIN:
        # scale and min share one u32: one coalesced load, two fp16 decodes
        e(f"    ld.global.u32 %r43, [%rd{80 + r}];")
        decode_half("%r43", sc)
        e("    shr.u32 %r43, %r43, 16;")
        decode_half("%r43", mn)
    else:
        load_half(f"%rd{80 + r}", sc)
    e(f"    mov.f32 {ab}, 0f00000000;")
    if NIBFMT:
        # One accumulator per packed byte: the low/high nibble pair is the only
        # 2-deep dependency left. A single accumulator made this an 8-deep FMA
        # chain and held Q4_K at ~10 GB/s (Q6_K, 4-deep, does 21).
        for a in acc:
            e(f"    mov.f32 {a}, 0f00000000;")
    for b in range(4):
        if b == 0:
            e(f"    and.b32 %r40, {qw}, 0xff;")
        elif b == 3:
            e(f"    shr.u32 %r40, {qw}, 24;")
        else:
            e(f"    shr.u32 %r40, {qw}, {8 * b};")
            e("    and.b32 %r40, %r40, 0xff;")
        if NIB:
            e("    and.b32 %r41, %r40, 0xf;")
            e("    shr.u32 %r42, %r40, 4;")
            if FMT == "q4" and not NIB_OFFSET:
                e("    sub.s32 %r41, %r41, 8;")
                e("    sub.s32 %r42, %r42, 8;")
            e("    cvt.rn.f32.s32 %f24, %r41;")
            e("    cvt.rn.f32.s32 %f25, %r42;")
            if NIBFMT:
                e(f"    fma.rn.f32 {acc[b]}, %f24, %f{XB[b]}, {acc[b]};")
                e(f"    fma.rn.f32 {acc[b]}, %f25, %f{XH[b]}, {acc[b]};")
            else:
                e(f"    fma.rn.f32 {ab}, %f24, %f{XB[b]}, {ab};")
                e(f"    fma.rn.f32 {ab}, %f25, %f{XH[b]}, {ab};")
        else:
            if SIGNED:
                e("    shl.b32 %r40, %r40, 24;")
                e("    shr.s32 %r40, %r40, 24;")
            e("    cvt.rn.f32.s32 %f24, %r40;")
            e(f"    fma.rn.f32 {ab}, %f24, %f{XB[b]}, {ab};")
    if NIBFMT:
        e(f"    add.f32 {acc[0]}, {acc[0]}, {acc[1]};")
        e(f"    add.f32 {acc[2]}, {acc[2]}, {acc[3]};")
        e(f"    add.f32 {ab}, {acc[0]}, {acc[2]};")
    if HASMIN:
        # mn is stored negated; two independent loop-carried chains (depth 1 each)
        e(f"    fma.rn.f32 %f{r}, {sc}, {ab}, %f{r};")
        e(f"    fma.rn.f32 %f{72 + r}, {mn}, %f32, %f{72 + r};")
    else:
        e(f"    fma.rn.f32 %f{r}, {sc}, {ab}, %f{r};")
        if NIB_OFFSET:
            # acc holds sum(n*x); remember sum(s*sum_x) so REDUCE can subtract 8x
            e(f"    fma.rn.f32 %f{112 + r}, {sc}, %f26, %f{112 + r};")

# ---- advance -------------------------------------------------------------
e = L.append
ADV = []
e = ADV.append
for r in range(R):
    e(f"    add.s64 %rd{64 + r}, %rd{64 + r}, 128;")
    e(f"    add.s64 %rd{80 + r}, %rd{80 + r}, {NB * SSC};")
e(f"    add.s64 %rd20, %rd20, {VAL * 4};")
e("    add.u32 %r9, %r9, -1;")
e = L.append
e("")
e("LOOP:")
e("    setp.ne.u32 %p2, %r9, 0;")
e("    @!%p2 bra REDUCE;")
for u in range(UNROLL):
    if u:
        # r9 was already decremented by the previous chunk: stop cleanly when
        # the k-chunk count is odd (k=1024/2048/3584 all hit both cases).
        e("    setp.eq.u32 %p3, %r9, 0;")
        e("    @%p3 bra REDUCE;")
    if u:
        # The body text is built once, so its subnormal-fallback labels must be
        # made unique per copy or the PTX is rejected for duplicate labels.
        L.extend(re.sub(r"\b(LSUB|LDONE)(\d+)", rf"\g<1>\g<2>_{u}", line) for line in BODY)
    else:
        L.extend(BODY)
    L.extend(ADV)
e("    bra LOOP;")
e("")
# ---- SWAR nibble-unpack path (Q4/Q4_K, R <= 4) ---------------------------
if SWAR:
    del L[MARK:]
    QW = [f"%r{16 + r}" for r in range(R)]
    SW = [f"%r{16 + R + r}" for r in range(R)]
    NL, NH, ST, LO, HI = (f"%r{16 + 2 * R + i}" for i in range(5))
    SLDFMT = "u32" if HASMIN else "u16"
    for r in range(R):
        e(f"    mov.f32 %f{r}, 0f00000000;")
        if NIB_OFFSET:
            e(f"    mov.f32 %f{112 + r}, 0f00000000;")
        if HASMIN:
            e(f"    mov.f32 %f{72 + r}, 0f00000000;")
    NBODY = []
    eb = NBODY.append
    for r in range(R):
        eb(f"    ld.global{QMOD}.u32 {QW[r]}, [%rd{64 + r}];")
        eb(f"    ld.global.{SLDFMT} {SW[r]}, [%rd{80 + r}];")
    eb("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
    eb("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd20+64];")
    if HASMIN:
        eb("    add.f32 %f32, %f16, %f17;")
        eb("    add.f32 %f33, %f18, %f19;")
        eb("    add.f32 %f34, %f20, %f21;")
        eb("    add.f32 %f35, %f22, %f23;")
        eb("    add.f32 %f32, %f32, %f33;")
        eb("    add.f32 %f34, %f34, %f35;")
        eb("    add.f32 %f32, %f32, %f34;")
    if NIB_OFFSET:
        eb("    add.f32 %f26, %f16, %f17;")
        eb("    add.f32 %f27, %f18, %f19;")
        eb("    add.f32 %f26, %f26, %f27;")
        eb("    add.f32 %f27, %f20, %f21;")
        eb("    add.f32 %f28, %f22, %f23;")
        eb("    add.f32 %f27, %f27, %f28;")
        eb("    add.f32 %f26, %f26, %f27;")
    # decode_half emits via module-level `e`, so rebind to NBODY for the row loop.
    e = NBODY.append
    for r in range(R):
        sc, mn, ab = f"%f{48 + r}", f"%f{56 + r}", f"%f{64 + r}"
        acc = [f"%f{80 + r * 4 + b}" for b in range(4)]
        eb(f"    // row {r}")
        if HASMIN:
            decode_half(SW[r], sc)
            eb(f"    shr.u32 {ST}, {SW[r]}, 16;")
            decode_half(ST, mn)
        else:
            decode_half(SW[r], sc)
        eb(f"    mov.f32 {ab}, 0f00000000;")
        for a in acc:
            eb(f"    mov.f32 {a}, 0f00000000;")
        eb(f"    and.b32 {NL}, {QW[r]}, 0x0f0f0f0f;")
        eb(f"    shr.u32 {NH}, {QW[r]}, 4;")
        eb(f"    and.b32 {NH}, {NH}, 0x0f0f0f0f;")
        for b in range(4):
            eb(f"    bfe.u32 {LO}, {NL}, {8 * b}, 8;")
            eb(f"    bfe.u32 {HI}, {NH}, {8 * b}, 8;")
            if FMT == "q4" and not NIB_OFFSET:
                # nib-8: exact in f32 for 0..15, matching the legacy integer sub
                eb("    cvt.rn.f32.u32 %f24, " + LO + ";")
                eb("    cvt.rn.f32.u32 %f25, " + HI + ";")
                eb("    sub.f32 %f24, %f24, 0f41000000;")
                eb("    sub.f32 %f25, %f25, 0f41000000;")
            else:
                eb("    cvt.rn.f32.s32 %f24, " + LO + ";")
                eb("    cvt.rn.f32.s32 %f25, " + HI + ";")
            eb(f"    fma.rn.f32 {acc[b]}, %f24, %f{XB[b]}, {acc[b]};")
            eb(f"    fma.rn.f32 {acc[b]}, %f25, %f{XH[b]}, {acc[b]};")
        eb(f"    add.f32 {acc[0]}, {acc[0]}, {acc[1]};")
        eb(f"    add.f32 {acc[2]}, {acc[2]}, {acc[3]};")
        eb(f"    add.f32 {ab}, {acc[0]}, {acc[2]};")
        if HASMIN:
            eb(f"    fma.rn.f32 %f{r}, {sc}, {ab}, %f{r};")
            eb(f"    fma.rn.f32 %f{72 + r}, {mn}, %f32, %f{72 + r};")
        else:
            eb(f"    fma.rn.f32 %f{r}, {sc}, {ab}, %f{r};")
            if NIB_OFFSET:
                eb(f"    fma.rn.f32 %f{112 + r}, {sc}, %f26, %f{112 + r};")
    e = L.append
    e("")
    e("LOOP:")
    e("    setp.ne.u32 %p2, %r9, 0;")
    e("    @!%p2 bra REDUCE;")
    for u in range(UNROLL):
        if u:
            e("    setp.eq.u32 %p3, %r9, 0;")
            e("    @%p3 bra REDUCE;")
        if u:
            L.extend(re.sub(r"\b(LSUB|LDONE)(\d+)", rf"\g<1>\g<2>_{u}", line) for line in NBODY)
        else:
            L.extend(NBODY)
        L.extend(ADV)
    e("    bra LOOP;")
    e("")
# ---- Pure-LOP + FP32 magic-bias zero-I2F path (Q8/Q6K/Q5K/Q4K) ----------
if LOP_FAST:
    del L[MARK:]
    e = L.append

    def _dec_scale(eb, src, fdst):
        if USE_CVTF16:
            eb(f"    cvt.u16.u32 %h0, {src};")
            eb(f"    cvt.f32.f16 {fdst}, %h0;")
        else:
            prev_e = globals().get("e")
            globals()["e"] = eb
            decode_half(src, fdst)
            globals()["e"] = prev_e

    if USE_CVTF16:
        # Insert .reg .b16 %h<2>; right after .reg .pred %p<8>;
        for idx, line in enumerate(L):
            if ".reg .pred" in line:
                L.insert(idx + 1, "    .reg .b16 %h<2>;")
                break

    for r in range(R):
        e(f"    mov.f32 %f{r}, 0f00000000;")
        if HASMIN:
            e(f"    mov.f32 %f{72 + r}, 0f00000000;")

    SLDFMT = "u32" if HASMIN else "u16"
    GRP = min(R, 4)
    QW = [f"%r{16 + i}" for i in range(GRP)]
    SW = [f"%r{16 + GRP + i}" for i in range(GRP)]

    NBODY = []
    eb = NBODY.append
    if NIBFMT:
        eb("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
        eb("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd20+64];")
        eb("    add.f32 %f32, %f16, %f17;")
        eb("    add.f32 %f33, %f18, %f19;")
        eb("    add.f32 %f34, %f20, %f21;")
        eb("    add.f32 %f35, %f22, %f23;")
        eb("    add.f32 %f32, %f32, %f33;")
        eb("    add.f32 %f34, %f34, %f35;")
        eb("    add.f32 %f32, %f32, %f34;")
    else:
        eb("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
        if HASMIN:
            eb("    add.f32 %f32, %f16, %f17;")
            eb("    add.f32 %f33, %f18, %f19;")
            eb("    add.f32 %f32, %f32, %f33;")

    for r0 in range(0, R, GRP):
        cnt = min(GRP, R - r0)
        # Hoist global weight + scale loads for MLP
        for gi in range(cnt):
            r = r0 + gi
            eb(f"    ld.global{QMOD}.u32 {QW[gi]}, [%rd{64 + r}];")
            eb(f"    ld.global.{SLDFMT} {SW[gi]}, [%rd{80 + r}];")
        for gi in range(cnt):
            r = r0 + gi
            qw = QW[gi]
            sw = SW[gi]
            if HASMIN:
                _dec_scale(eb, sw, "%f48")
                eb(f"    shr.u32 %r44, {sw}, 16;")
                _dec_scale(eb, "%r44", "%f49")
            else:
                _dec_scale(eb, sw, "%f48")

            if FMT in ("q8", "q6k"):
                # Signed i8 (-128..127): flip sign bit -> u8, single shr 16,
                # pure LOP+FP32 magic bias (0 I2F, 1 slow-pipe op per 4 weights).
                eb(f"    xor.b32 %r40, {qw}, 0x80808080;")
                eb("    shr.u32 %r41, %r40, 16;")
                eb("    and.b32 %r42, %r40, 0x000000ff;")
                eb("    and.b32 %r43, %r40, 0x0000ff00;")
                eb("    or.b32 %r42, %r42, 0x4b000000;")
                eb("    or.b32 %r43, %r43, 0x47000000;")
                eb("    mov.b32 %f24, %r42;")
                eb("    mov.b32 %f25, %r43;")
                eb("    sub.f32 %f24, %f24, 0f4b000080;")
                eb("    sub.f32 %f25, %f25, 0f47008000;")
                eb("    mul.f32 %f64, %f24, %f16;")
                eb("    mul.f32 %f65, %f25, %f17;")
                eb("    and.b32 %r42, %r41, 0x000000ff;")
                eb("    and.b32 %r43, %r41, 0x0000ff00;")
                eb("    or.b32 %r42, %r42, 0x4b000000;")
                eb("    or.b32 %r43, %r43, 0x47000000;")
                eb("    mov.b32 %f26, %r42;")
                eb("    mov.b32 %f27, %r43;")
                eb("    sub.f32 %f26, %f26, 0f4b000080;")
                eb("    sub.f32 %f27, %f27, 0f47008000;")
                eb("    fma.rn.f32 %f64, %f26, %f18, %f64;")
                eb("    fma.rn.f32 %f65, %f27, %f19, %f65;")
                eb("    add.f32 %f64, %f64, %f65;")
                eb(f"    fma.rn.f32 %f{r}, %f48, %f64, %f{r};")
            elif FMT == "q5k":
                # Unsigned u5 (0..31): single shr 16, pure LOP+FP32 magic bias.
                eb(f"    shr.u32 %r41, {qw}, 16;")
                eb(f"    and.b32 %r42, {qw}, 0x000000ff;")
                eb(f"    and.b32 %r43, {qw}, 0x0000ff00;")
                eb("    or.b32 %r42, %r42, 0x4b000000;")
                eb("    or.b32 %r43, %r43, 0x47000000;")
                eb("    mov.b32 %f24, %r42;")
                eb("    mov.b32 %f25, %r43;")
                eb("    sub.f32 %f24, %f24, 0f4b000000;")
                eb("    sub.f32 %f25, %f25, 0f47000000;")
                eb("    mul.f32 %f64, %f24, %f16;")
                eb("    mul.f32 %f65, %f25, %f17;")
                eb("    and.b32 %r42, %r41, 0x000000ff;")
                eb("    and.b32 %r43, %r41, 0x0000ff00;")
                eb("    or.b32 %r42, %r42, 0x4b000000;")
                eb("    or.b32 %r43, %r43, 0x47000000;")
                eb("    mov.b32 %f26, %r42;")
                eb("    mov.b32 %f27, %r43;")
                eb("    sub.f32 %f26, %f26, 0f4b000000;")
                eb("    sub.f32 %f27, %f27, 0f47000000;")
                eb("    fma.rn.f32 %f64, %f26, %f18, %f64;")
                eb("    fma.rn.f32 %f65, %f27, %f19, %f65;")
                eb("    add.f32 %f64, %f64, %f65;")
                eb(f"    fma.rn.f32 %f{r}, %f48, %f64, %f{r};")
                eb(f"    fma.rn.f32 %f{72 + r}, %f49, %f32, %f{72 + r};")
            elif FMT == "q4k":
                # Unsigned u4 nibbles (0..15): single shr 16, pure LOP+FP32 magic bias.
                eb(f"    shr.u32 %r41, {qw}, 16;")
                # byte 0
                eb(f"    and.b32 %r42, {qw}, 0x0000000f;")
                eb(f"    and.b32 %r43, {qw}, 0x000000f0;")
                eb("    or.b32 %r42, %r42, 0x4b000000;")
                eb("    or.b32 %r43, %r43, 0x49000000;")
                eb("    mov.b32 %f24, %r42; mov.b32 %f25, %r43;")
                eb("    sub.f32 %f24, %f24, 0f4b000000;")
                eb("    sub.f32 %f25, %f25, 0f49000000;")
                eb("    mul.f32 %f64, %f24, %f16;")
                eb("    mul.f32 %f65, %f25, %f20;")
                # byte 1
                eb(f"    and.b32 %r42, {qw}, 0x00000f00;")
                eb(f"    and.b32 %r43, {qw}, 0x0000f000;")
                eb("    or.b32 %r42, %r42, 0x47000000;")
                eb("    or.b32 %r43, %r43, 0x45000000;")
                eb("    mov.b32 %f24, %r42; mov.b32 %f25, %r43;")
                eb("    sub.f32 %f24, %f24, 0f47000000;")
                eb("    sub.f32 %f25, %f25, 0f45000000;")
                eb("    fma.rn.f32 %f64, %f24, %f17, %f64;")
                eb("    fma.rn.f32 %f65, %f25, %f21, %f65;")
                # byte 2
                eb("    and.b32 %r42, %r41, 0x0000000f;")
                eb("    and.b32 %r43, %r41, 0x000000f0;")
                eb("    or.b32 %r42, %r42, 0x4b000000;")
                eb("    or.b32 %r43, %r43, 0x49000000;")
                eb("    mov.b32 %f24, %r42; mov.b32 %f25, %r43;")
                eb("    sub.f32 %f24, %f24, 0f4b000000;")
                eb("    sub.f32 %f25, %f25, 0f49000000;")
                eb("    fma.rn.f32 %f64, %f24, %f18, %f64;")
                eb("    fma.rn.f32 %f65, %f25, %f22, %f65;")
                # byte 3
                eb("    and.b32 %r42, %r41, 0x00000f00;")
                eb("    and.b32 %r43, %r41, 0x0000f000;")
                eb("    or.b32 %r42, %r42, 0x47000000;")
                eb("    or.b32 %r43, %r43, 0x45000000;")
                eb("    mov.b32 %f24, %r42; mov.b32 %f25, %r43;")
                eb("    sub.f32 %f24, %f24, 0f47000000;")
                eb("    sub.f32 %f25, %f25, 0f45000000;")
                eb("    fma.rn.f32 %f64, %f24, %f19, %f64;")
                eb("    fma.rn.f32 %f65, %f25, %f23, %f65;")
                eb("    add.f32 %f64, %f64, %f65;")
                eb(f"    fma.rn.f32 %f{r}, %f48, %f64, %f{r};")
                eb(f"    fma.rn.f32 %f{72 + r}, %f49, %f32, %f{72 + r};")

    e("LOOP:")
    e("    setp.ne.u32 %p2, %r9, 0;")
    e("    @!%p2 bra REDUCE;")
    for u in range(UNROLL):
        if u:
            e("    setp.eq.u32 %p3, %r9, 0;")
            e("    @%p3 bra REDUCE;")
        if u:
            L.extend(re.sub(r"\b(LSUB|LDONE)(\d+)", rf"\g<1>\g<2>_{u}", line) for line in NBODY)
        else:
            L.extend(NBODY)
        L.extend(ADV)
    e("    bra LOOP;")
    e("")
# ---- Pure-LOP v2.u32 (8 B/lane) fast path for Q6_K / Q5_K ----------------
# Each warp processes 256 values per iteration (32 lanes x 8 B = 256 B = 2 full
# cache lines, 100% coalesced). Compared with the 4 B/lane path this halves the
# number of scale loads, scale decodes, and loop iterations with zero repack
# and zero extra VRAM. Requires K % 256 == 0 (guaranteed by Q6_K/Q5_K blocks).
LOP_V2 = (
    LOP_FAST
    and FMT in ("q6k", "q5k")
    and R <= 4
    and os.environ.get("KLLM_GEMV_V2", "1") == "1"
)
if LOP_V2:
    # Rebuild completely after .reg declarations
    reg_end = next(i for i, ln in enumerate(L) if ln.startswith("    .reg .pred")) + 1
    del L[reg_end:]
    e = L.append
    if USE_CVTF16:
        e("    .reg .b16 %h<2>;")
    e("")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    mov.u32 %r2, %tid.x;")
    e("    shr.u32 %r3, %r2, 5;")
    e(f"    mad.lo.u32 %r4, %r1, {W}, %r3;")
    e(f"    mul.lo.u32 %r4, %r4, {R};")
    e("    ld.param.u32 %r5, [m];")
    e("    ld.param.u32 %r7, [k];")
    e("    setp.ge.u32 %p1, %r4, %r5;")
    e("    @%p1 bra DONE;")
    e("    and.b32 %r6, %r2, 31;")
    e("    shr.u32 %r9, %r7, 8;")   # k / 256 iterations
    if FMT == "q6k":
        e("    shr.u32 %r11, %r6, 1;")  # grp 0..15 (16 vals/group, 2 lanes/group)
        e("    and.b32 %r10, %r6, 1;")  # g   0..1  (8 vals/lane)
        e("    shr.u32 %r22, %r7, 4;")  # nb16 = k / 16
        e("    mul.wide.u32 %rd30, %r7, 1;")    # q row stride = k bytes
        e("    mul.wide.u32 %rd31, %r22, 2;")   # s row stride = (k/16)*2 bytes
        e("    mul.wide.u32 %rd10, %r6, 8;")    # lane * 8 bytes
        e("    mul.wide.u32 %rd15, %r11, 2;")   # grp * 2 bytes
        e("    mul.wide.u32 %rd21, %r6, 32;")   # lane * 8 floats = 32 bytes
        S_STEP = 32
    else:  # q5k
        e("    shr.u32 %r11, %r6, 2;")  # br 0..7 (32 vals/block, 4 lanes/block)
        e("    and.b32 %r10, %r6, 3;")  # g  0..3 (8 vals/lane)
        e("    shr.u32 %r22, %r7, 5;")  # nb32 = k / 32
        e("    mul.wide.u32 %rd30, %r7, 1;")    # q row stride = k bytes
        e("    mul.wide.u32 %rd31, %r22, 4;")   # s/mn row stride = (k/32)*4 bytes
        e("    mul.wide.u32 %rd10, %r6, 8;")    # lane * 8 bytes
        e("    mul.wide.u32 %rd15, %r11, 4;")   # br * 4 bytes
        e("    mul.wide.u32 %rd21, %r6, 32;")   # lane * 8 floats = 32 bytes
        S_STEP = 32

    e("    ld.param.u64 %rd8, [q_ptr];")
    e("    cvt.u64.u32 %rd9, %r4;")
    e("    mul.lo.s64 %rd9, %rd9, %rd30;")
    e("    add.s64 %rd8, %rd8, %rd9;")
    e("    add.s64 %rd8, %rd8, %rd10;")
    e("    ld.param.u64 %rd12, [s_ptr];")
    e("    cvt.u64.u32 %rd13, %r4;")
    e("    mul.lo.s64 %rd13, %rd13, %rd31;")
    e("    add.s64 %rd12, %rd12, %rd13;")
    e("    add.s64 %rd12, %rd12, %rd15;")
    e("    ld.param.u64 %rd20, [x_ptr];")
    e("    add.s64 %rd20, %rd20, %rd21;")
    for r in range(R):
        if r == 0:
            e("    mov.b64 %rd64, %rd8;")
            e("    mov.b64 %rd80, %rd12;")
        else:
            e(f"    mul.lo.s64 %rd29, %rd30, {r};")
            e(f"    add.s64 %rd{64 + r}, %rd8, %rd29;")
            e(f"    mul.lo.s64 %rd29, %rd31, {r};")
            e(f"    add.s64 %rd{80 + r}, %rd12, %rd29;")
        e(f"    mov.f32 %f{r}, 0f00000000;")
        if FMT == "q5k":
            e(f"    mov.f32 %f{72 + r}, 0f00000000;")

    SLDFMT = "u32" if FMT == "q5k" else "u16"
    VBODY = []
    eb = VBODY.append
    eb("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
    eb("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd20+16];")
    if FMT == "q5k":
        eb("    add.f32 %f32, %f16, %f17;")
        eb("    add.f32 %f33, %f18, %f19;")
        eb("    add.f32 %f34, %f20, %f21;")
        eb("    add.f32 %f35, %f22, %f23;")
        eb("    add.f32 %f32, %f32, %f33;")
        eb("    add.f32 %f34, %f34, %f35;")
        eb("    add.f32 %f32, %f32, %f34;")
    # Hoist all R v2.u32 weight loads + scale loads for MLP
    for r in range(R):
        eb(f"    ld.global{QMOD}.v2.u32 {{%r{16 + 2 * r},%r{17 + 2 * r}}}, [%rd{64 + r}];")
        eb(f"    ld.global.{SLDFMT} %r{24 + r}, [%rd{80 + r}];")
    for r in range(R):
        if FMT == "q5k":
            _dec_scale(eb, f"%r{24 + r}", "%f48")
            eb(f"    shr.u32 %r44, %r{24 + r}, 16;")
            _dec_scale(eb, "%r44", "%f49")
        else:
            _dec_scale(eb, f"%r{24 + r}", "%f48")
        sub0 = "0f4b000080" if FMT == "q6k" else "0f4b000000"
        sub1 = "0f47008000" if FMT == "q6k" else "0f47000000"
        for hi_idx, xf in ((0, (16, 17, 18, 19)), (1, (20, 21, 22, 23))):
            qw = f"%r{16 + 2 * r + hi_idx}"
            if FMT == "q6k":
                eb(f"    xor.b32 %r40, {qw}, 0x80808080;")
            else:
                eb(f"    mov.u32 %r40, {qw};")
            eb("    shr.u32 %r41, %r40, 16;")
            eb("    and.b32 %r42, %r40, 0x000000ff;")
            eb("    and.b32 %r43, %r40, 0x0000ff00;")
            eb("    or.b32 %r42, %r42, 0x4b000000;")
            eb("    or.b32 %r43, %r43, 0x47000000;")
            eb("    mov.b32 %f24, %r42; mov.b32 %f25, %r43;")
            eb(f"    sub.f32 %f24, %f24, {sub0};")
            eb(f"    sub.f32 %f25, %f25, {sub1};")
            if hi_idx == 0:
                eb(f"    mul.f32 %f64, %f24, %f{xf[0]};")
                eb(f"    mul.f32 %f65, %f25, %f{xf[1]};")
            else:
                eb(f"    fma.rn.f32 %f64, %f24, %f{xf[0]}, %f64;")
                eb(f"    fma.rn.f32 %f65, %f25, %f{xf[1]}, %f65;")
            eb("    and.b32 %r42, %r41, 0x000000ff;")
            eb("    and.b32 %r43, %r41, 0x0000ff00;")
            eb("    or.b32 %r42, %r42, 0x4b000000;")
            eb("    or.b32 %r43, %r43, 0x47000000;")
            eb("    mov.b32 %f26, %r42; mov.b32 %f27, %r43;")
            eb(f"    sub.f32 %f26, %f26, {sub0};")
            eb(f"    sub.f32 %f27, %f27, {sub1};")
            eb(f"    fma.rn.f32 %f64, %f26, %f{xf[2]}, %f64;")
            eb(f"    fma.rn.f32 %f65, %f27, %f{xf[3]}, %f65;")
        eb("    add.f32 %f64, %f64, %f65;")
        eb(f"    fma.rn.f32 %f{r}, %f48, %f64, %f{r};")
        if FMT == "q5k":
            eb(f"    fma.rn.f32 %f{72 + r}, %f49, %f32, %f{72 + r};")

    VADV = []
    for r in range(R):
        VADV.append(f"    add.s64 %rd{64 + r}, %rd{64 + r}, 256;")
        VADV.append(f"    add.s64 %rd{80 + r}, %rd{80 + r}, {S_STEP};")
    VADV.append("    add.s64 %rd20, %rd20, 1024;")
    VADV.append("    add.u32 %r9, %r9, -1;")

    e("LOOP:")
    e("    setp.ne.u32 %p2, %r9, 0;")
    e("    @!%p2 bra REDUCE;")
    for u in range(2):
        if u:
            e("    setp.eq.u32 %p3, %r9, 0;")
            e("    @%p3 bra REDUCE;")
            L.extend(re.sub(r"\b(LSUB|LDONE)(\d+)", rf"\g<1>\g<2>_{u}", line) for line in VBODY)
        else:
            L.extend(VBODY)
        L.extend(VADV)
    e("    bra LOOP;")
    e("")
# ---- reduce + store ------------------------------------------------------
e("REDUCE:")
for r in range(R):
    if HASMIN:
        e(f"    add.f32 %f{r}, %f{r}, %f{72 + r};")
    if NIB_OFFSET:
        e(f"    fma.rn.f32 %f{r}, %f{112 + r}, 0fC1000000, %f{r};")
    for off in (16, 8, 4, 2, 1):
        e(f"    mov.b32 %r50, %f{r};")
        e(f"    shfl.sync.down.b32 %r51, %r50, {off}, 0x1f, 0xffffffff;")
        e("    mov.b32 %f100, %r51;")
        e(f"    add.f32 %f{r}, %f{r}, %f100;")
e("    setp.ne.u32 %p4, %r6, 0;")
e("    @%p4 bra DONE;")
for r in range(R):
    e(f"    add.u32 %r52, %r4, {r};")
    e("    setp.ge.u32 %p5, %r52, %r5;")
    e(f"    @%p5 bra SKIP{r};")
    e("    ld.param.u64 %rd60, [y_ptr];")
    e("    mul.wide.u32 %rd61, %r52, 4;")
    e("    add.s64 %rd60, %rd60, %rd61;")
    e(f"    st.global.f32 [%rd60], %f{r};")
    e(f"SKIP{r}:")
e("DONE:")
e("    ret;")
e("}")

with open(OUT, "w") as fh:
    fh.write("\n".join(L) + "\n")
print(f"wrote {OUT}  fmt={FMT} R={R} W={W} sm_{SM}")
