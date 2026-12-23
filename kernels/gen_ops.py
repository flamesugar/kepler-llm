#!/usr/bin/env python3
"""Elementwise / recurrent ops for Kepler (sm_30), emitted as one PTX module.

    gen_ops.py <out.ptx> [sm]

Entry points
------------
  gdn            gated delta-net recurrence for one layer, all heads in parallel
  l2norm_heads   in-place per-head l2 normalisation
  rmsnorm_w      out = x * rsqrt(mean(x^2)+eps) * w          (n elements)
  conv_silu      depthwise conv (kernel 4) over history+current, then SiLU,
                 and shift the 3-token state ring
  gdn_prep       alpha/beta projections -> decay=exp(softplus(a+dt)*ssm_a), beta=sigmoid
  gated_rmsnorm  out = rmsnorm(out) * w * silu(z), per head
  silu_mul       fg = silu(fg) * fu
  add            dst = a + b

Layouts follow ggml / the CPU reference in src/forward_cpu.c.
"""
import hashlib
import os
import re
import sys
from arch import ptx_version

OUT = sys.argv[1]
SM = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("KLLM_SM", "30")

L = []
e = L.append

e(f".version {ptx_version(SM)}")
e(f".target sm_{SM}")
e(".address_size 64")
e("")
e(f"// kepler-llm ops  sm={SM}")
e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")


def log(s_):
    e(f"    // gen {s_}")


def bfly(facc, ftmp, reg_r, reg_t):
    """Butterfly all-reduce (sum); every lane ends with the total."""
    for off in (16, 8, 4, 2, 1):
        e(f"    mov.b32 %r{reg_r}, %f{facc};")
        e(f"    shfl.sync.bfly.b32 %r{reg_t}, %r{reg_r}, {off}, 0x1f, 0xffffffff;")
        e(f"    mov.b32 %f{ftmp}, %r{reg_t};")
        e(f"    add.f32 %f{facc}, %f{facc}, %f{ftmp};")


def bfly_ord(fval, fidx, fout, reg_r, reg_t):
    """Butterfly f32 all-reduce where ties go to the lower index: after a few
    `bfly` steps CUDA shfl.bfly returns an unspecified lane's value (unlike
    shfl.down, it is not exact under divergence), so re-derive the value from
    the agreed index instead of trusting the copy."""
    for off in (16, 8, 4, 2, 1):
        e(f"    mov.u32 %r{reg_r}, %r{fidx};")
        e(f"    shfl.sync.bfly.b32 %r{reg_t}, %r{reg_r}, {off}, 0x1f, 0xffffffff;")
        e(f"    min.u32 %r{reg_r}, %r{reg_r}, %r{reg_t};")
        e(f"    mov.u32 %r{reg_t}, %r{reg_r};")
        e(f"    mov.b32 %r{reg_r}, %f{fval};")   # shfl's source must be .u32
        e(f"    shfl.sync.idx.b32 %r{reg_r}, %r{reg_r}, %r{reg_t}, 0x1f, 0xffffffff;")
        e(f"    mov.b32 %f{fout}, %r{reg_r};")

def mrope_sel(tag, breg=None):
    """Emit the interleaved-mrope position pick for pair index %r21.

    The scalar position stays the default; with a non-null mpos_ptr the
    effective row follows forward_cpu.c rope_imrope(): s = i % sect over the
    rope_sections sum (s3 is zero for imrope models), sectors cycle t/h/w
    while s stays within the section budgets, and the tail uses position 0.
    The Qwen3.5-VL projector uses this for image pads; plain decode passes a
    matching (pos,pos,pos) triple. `breg` selects a row of an [B][3] array.
    """
    e("    mov.u32 %mx4, %r4;")
    e("    ld.param.u64 %mxd0, [mpos_ptr];")
    e("    setp.eq.u64 %mxp0, %mxd0, 0;")
    e(f"    @%mxp0 bra {tag}_MPDONE;")
    if breg:
        e(f"    cvt.u64.u32 %mxd1, {breg};")
        e("    mul.lo.u64 %mxd1, %mxd1, 12;")
        e("    add.s64 %mxd0, %mxd0, %mxd1;")
    e("    ld.param.u32 %mx1, [s0];")
    e("    ld.param.u32 %mx2, [s1];")
    e("    add.u32 %mx3, %mx1, %mx2;")
    e("    ld.param.u32 %mx5, [s2];")
    e("    add.u32 %mx3, %mx3, %mx5;")          # mx3 = section sum
    e("    mov.u32 %mx0, 0;")
    e("    setp.eq.u32 %mxp1, %mx3, 0;")
    e(f"    @%mxp1 bra {tag}_MPMOD;")
    e("    rem.u32 %mx0, %r21, %mx3;")          # mx0 = s
    e(f"{tag}_MPMOD:")
    e("    rem.u32 %mx6, %mx0, 3;")             # sector = s % 3
    e("    setp.eq.u32 %mxp2, %mx6, 0;")
    e("    setp.eq.u32 %mxp3, %mx6, 1;")
    e("    setp.eq.u32 %mxp4, %mx6, 2;")
    e("    mul.lo.u32 %mx5, %mx1, 3;")
    e("    setp.lt.u32 %mxp5, %mx0, %mx5;")
    e("    and.pred %mxp2, %mxp2, %mxp5;")      # t sector and in budget
    e("    ld.param.u32 %mx2, [s1];")
    e("    mul.lo.u32 %mx5, %mx2, 3;")
    e("    setp.lt.u32 %mxp5, %mx0, %mx5;")
    e("    and.pred %mxp3, %mxp3, %mxp5;")      # h sector and in budget
    e("    ld.param.u32 %mx6, [s2];")
    e("    mul.lo.u32 %mx5, %mx6, 3;")
    e("    setp.lt.u32 %mxp5, %mx0, %mx5;")
    e("    and.pred %mxp4, %mxp4, %mxp5;")      # w sector and in budget
    e("    mov.u32 %mx4, 0;")
    e("    @%mxp2 ld.global.u32 %mx4, [%mxd0];")
    e("    @%mxp3 ld.global.u32 %mx4, [%mxd0+4];")
    e("    @%mxp4 ld.global.u32 %mx4, [%mxd0+8];")
    e(f"{tag}_MPDONE:")


# ---------------------------------------------------------------- gdn --------
e(".visible .entry gdn(")
e("    .param .u64 s_ptr,")
e("    .param .u64 q_ptr,")
e("    .param .u64 k_ptr,")
e("    .param .u64 v_ptr,")
e("    .param .u64 decay_ptr,")
e("    .param .u64 beta_ptr,")
e("    .param .u64 out_ptr,")
e("    .param .u32 kdim,")
e("    .param .u32 nheads,")
e("    .param .u32 nkgroup,")
e("    .param .u32 wpb,")
e("    .param .u32 bph,")
e("    .param .f32 oscale,")
e("    .param .u32 ntok,")
e("    .param .u64 qstride,")
e("    .param .u64 dstride,")
e("    .param .u64 ostride")
e(")")
e("{")
e("    .reg .u32 %r<48>;")
e("    .reg .u64 %rd<32>;")
e("    .reg .f32 %f<32>;")
e("    .reg .pred %p<8>;")
e("    ld.param.u32 %r0, [kdim];")
e("    ld.param.u32 %r1, [nheads];")
e("    ld.param.u32 %r2, [wpb];")
e("    ld.param.u32 %r3, [bph];")
e("    mov.u32 %r4, %tid.x;")
e("    mov.u32 %r5, %ctaid.x;")
e("    shr.u32 %r6, %r4, 5;")
e("    and.b32 %r7, %r4, 31;")
e("    div.u32 %r8, %r5, %r3;")
e("    rem.u32 %r9, %r5, %r3;")
e("    mul.lo.u32 %r10, %r9, %r2;")
e("    add.u32 %r11, %r10, %r6;")
e("    shl.b32 %r12, %r7, 2;")
e("    ld.param.u32 %r19, [nkgroup];")
e("    div.u32 %r20, %r1, %r19;")   # v-heads per key-head
e("    rem.u32 %r21, %r8, %r19;")   # key-head = v-head % nkgroup (ggml order)
e("    mul.lo.u32 %r13, %r8, %r0;")
e("    add.u32 %r14, %r13, %r11;")
e("    mul.lo.u32 %r15, %r14, %r0;")
e("    add.u32 %r16, %r15, %r12;")
e("    mul.wide.u32 %rd1, %r16, 4;")
e("    ld.param.u64 %rd0, [s_ptr];")
e("    add.s64 %rd2, %rd0, %rd1;")
e("    mul.lo.u32 %r17, %r21, %r0;")
e("    add.u32 %r18, %r17, %r12;")
e("    mul.wide.u32 %rd3, %r18, 4;")
e("    ld.param.u64 %rd4, [k_ptr];")
e("    add.s64 %rd5, %rd4, %rd3;")
e("    ld.param.u64 %rd6, [q_ptr];")
e("    add.s64 %rd7, %rd6, %rd3;")
e("    mul.wide.u32 %rd8, %r14, 4;")
e("    ld.param.u64 %rd9, [v_ptr];")
e("    add.s64 %rd10, %rd9, %rd8;")
e("    ld.param.u64 %rd11, [out_ptr];")
e("    add.s64 %rd12, %rd11, %rd8;")
e("    ld.param.u32 %r31, [ntok];")
e("    ld.param.u64 %rd20, [qstride];")
e("    ld.param.u64 %rd21, [dstride];")
e("    ld.param.u64 %rd22, [ostride];")
e("    mov.u32 %r30, 0;")
e("    mov.u64 %rd25, 0;")
# The warp keeps this output row's state in f0..f3 for the whole chunk: the
# tokens are already processed in order inside one thread, so there is no
# reason to round-trip 512 B of state through global memory per token.
e("    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];")
e("GDNT:")
e("    mul.wide.u32 %rd13, %r8, 4;")
e("    ld.param.u64 %rd14, [decay_ptr];")
e("    add.s64 %rd14, %rd14, %rd13;")
e("    add.s64 %rd14, %rd14, %rd25;")
e("    ld.global.f32 %f12, [%rd14];")
e("    ld.param.u64 %rd15, [beta_ptr];")
e("    add.s64 %rd15, %rd15, %rd13;")
e("    add.s64 %rd15, %rd15, %rd25;")
e("    ld.global.f32 %f13, [%rd15];")
e("    ld.global.f32 %f14, [%rd10];")
e("    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd5];")
e("    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd7];")
e("    mul.f32 %f0, %f0, %f12;")
e("    mul.f32 %f1, %f1, %f12;")
e("    mul.f32 %f2, %f2, %f12;")
e("    mul.f32 %f3, %f3, %f12;")
e("    mul.f32 %f16, %f0, %f4;")
e("    fma.rn.f32 %f16, %f1, %f5, %f16;")
e("    fma.rn.f32 %f16, %f2, %f6, %f16;")
e("    fma.rn.f32 %f16, %f3, %f7, %f16;")
e("    mov.f32 %f17, %f16;")
bfly(17, 18, 24, 25)
e("    sub.f32 %f15, %f14, %f17;")
e("    mul.f32 %f15, %f15, %f13;")
e("    fma.rn.f32 %f0, %f4, %f15, %f0;")
e("    fma.rn.f32 %f1, %f5, %f15, %f1;")
e("    fma.rn.f32 %f2, %f6, %f15, %f2;")
e("    fma.rn.f32 %f3, %f7, %f15, %f3;")
e("    mul.f32 %f16, %f0, %f8;")
e("    fma.rn.f32 %f16, %f1, %f9, %f16;")
e("    fma.rn.f32 %f16, %f2, %f10, %f16;")
e("    fma.rn.f32 %f16, %f3, %f11, %f16;")
e("    mov.f32 %f17, %f16;")
bfly(17, 18, 24, 25)
e("    ld.param.f32 %f19, [oscale];")
e("    mul.f32 %f17, %f17, %f19;")
e("    setp.eq.u32 %p0, %r7, 0;")
e("    @%p0 st.global.f32 [%rd12], %f17;")
e("    add.s64 %rd5, %rd5, %rd20;")
e("    add.s64 %rd7, %rd7, %rd20;")
e("    add.s64 %rd10, %rd10, %rd20;")
e("    add.s64 %rd12, %rd12, %rd22;")
e("    add.s64 %rd25, %rd25, %rd21;")
e("    add.u32 %r30, %r30, 1;")
e("    setp.lt.u32 %p5, %r30, %r31;")
e("    @%p5 bra GDNT;")
e("    st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};")
e("    ret;")
e("}")
e("")


# ------------------------------------------------------- l2norm_heads --------
e(".visible .entry l2norm_heads(")
e("    .param .u64 x_ptr,")
e("    .param .u32 kdim,")
e("    .param .u32 nheads,")
e("    .param .f32 eps,")
e("    .param .u64 stride")
e(")")
e("{")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<16>;")
e("    .reg .pred %p<4>;")
e("    ld.param.u32 %r0, [kdim];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    shl.b32 %r3, %r1, 2;")
e("    mul.lo.u32 %r4, %r2, %r0;")
e("    add.u32 %r4, %r4, %r3;")
e("    mul.wide.u32 %rd1, %r4, 4;")
e("    ld.param.u64 %rd0, [x_ptr];")
e("    mov.u32 %r8, %ctaid.y;")
e("    ld.param.u64 %rd8, [stride];")
e("    cvt.u64.u32 %rd9, %r8;")
e("    mul.lo.s64 %rd9, %rd9, %rd8;")
e("    add.s64 %rd0, %rd0, %rd9;")
e("    add.s64 %rd2, %rd0, %rd1;")
e("    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];")
e("    mul.f32 %f4, %f0, %f0;")
e("    fma.rn.f32 %f4, %f1, %f1, %f4;")
e("    fma.rn.f32 %f4, %f2, %f2, %f4;")
e("    fma.rn.f32 %f4, %f3, %f3, %f4;")
e("    mov.f32 %f6, %f4;")
bfly(6, 7, 24, 25)
e("    ld.param.f32 %f8, [eps];")
e("    add.f32 %f6, %f6, %f8;")
e("    rsqrt.approx.f32 %f8, %f6;")
e("    mul.f32 %f0, %f0, %f8;")
e("    mul.f32 %f1, %f1, %f8;")
e("    mul.f32 %f2, %f2, %f8;")
e("    mul.f32 %f3, %f3, %f8;")
e("    st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};")
e("    ret;")
e("}")
e("")


# ------------------------------------------------------------ rmsnorm_w ------
e(".visible .entry rmsnorm_w(")
e("    .param .u64 x_ptr,")
e("    .param .u64 w_ptr,")
e("    .param .u64 o_ptr,")
e("    .param .u32 n,")
e("    .param .f32 eps")
e(")")
e("{")
e("    .shared .align 4 .b8 sh[32];")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<20>;")
e("    .reg .pred %p<8>;")
e("    .shared .align 4 .f32 sv[128];")
e("    .shared .align 4 .u32 si[128];")
e("    ld.param.u32 %r0, [n];")
e("    mov.u32 %r1, %tid.x;")
e("    shr.u32 %r2, %r1, 5;")
e("    and.b32 %r3, %r1, 31;")
e("    ld.param.u64 %rd0, [x_ptr];")
e("    ld.param.u64 %rd1, [w_ptr];")
e("    ld.param.u64 %rd2, [o_ptr];")
e("    mov.u32 %r7, %ctaid.y;")
e("    mul.lo.u32 %r7, %r7, %r0;")
e("    mul.wide.u32 %rd5, %r7, 4;")
e("    add.s64 %rd0, %rd0, %rd5;")
e("    add.s64 %rd2, %rd2, %rd5;")
e("    mov.f32 %f0, 0f00000000;")
e("    mov.u32 %r4, %r1;")
e("RMSL:")
e("    setp.ge.u32 %p0, %r4, %r0;")
e("    @%p0 bra RMSD;")
e("    mul.wide.u32 %rd3, %r4, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    ld.global.f32 %f1, [%rd4];")
e("    fma.rn.f32 %f0, %f1, %f1, %f0;")
e("    add.u32 %r4, %r4, 256;")
e("    bra RMSL;")
e("RMSD:")
bfly(0, 2, 10, 11)
e("    setp.eq.u32 %p1, %r3, 0;")
e("    mov.u32 %r5, sh;")
e("    mad.lo.u32 %r6, %r2, 4, %r5;")
e("    @%p1 st.shared.f32 [%r6], %f0;")
e("    bar.sync 0;")
e("    setp.ne.u32 %p2, %r2, 0;")
e("    @%p2 bra RMSW;")
e("    mov.f32 %f3, 0f00000000;")
e("    mad.lo.u32 %r6, %r3, 4, %r5;")
e("    setp.lt.u32 %p3, %r3, 8;")
e("    @%p3 ld.shared.f32 %f3, [%r6];")
bfly(3, 2, 10, 11)
e("    setp.eq.u32 %p4, %r3, 0;")
e("    mov.u32 %r7, sh;")
e("    @%p4 st.shared.f32 [%r7], %f3;")
e("RMSW:")
e("    bar.sync 0;")
e("    mov.u32 %r8, sh;")
e("    ld.shared.f32 %f4, [%r8];")
e("    cvt.rn.f32.u32 %f5, %r0;")
e("    div.rn.f32 %f6, %f4, %f5;")
e("    ld.param.f32 %f7, [eps];")
e("    add.f32 %f6, %f6, %f7;")
e("    rsqrt.approx.f32 %f6, %f6;")
e("    mov.u32 %r9, %r1;")
e("RMSL2:")
e("    setp.ge.u32 %p5, %r9, %r0;")
e("    @%p5 bra RMSD2;")
e("    mul.wide.u32 %rd3, %r9, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    add.s64 %rd5, %rd1, %rd3;")
e("    add.s64 %rd6, %rd2, %rd3;")
e("    ld.global.f32 %f8, [%rd4];")
e("    ld.global.f32 %f9, [%rd5];")
e("    mul.f32 %f8, %f8, %f6;")
e("    mul.f32 %f8, %f8, %f9;")
e("    st.global.f32 [%rd6], %f8;")
e("    add.u32 %r9, %r9, 256;")
e("    bra RMSL2;")
e("RMSD2:")
e("    ret;")
e("}")
e("")


# ----------------------------------------------------- add_rmsnorm ----------
# x += a, then out = rmsnorm(x) * w, in one CTA. Same thread mapping, fma
# order and butterfly/shared reduction as rmsnorm_w, so both the updated x
# and the normalised output are bit-identical to vadd followed by rmsnorm_w.
e(".visible .entry add_rmsnorm(")
e("    .param .u64 x_ptr,")
e("    .param .u64 a_ptr,")
e("    .param .u64 w_ptr,")
e("    .param .u64 o_ptr,")
e("    .param .u32 n,")
e("    .param .f32 eps")
e(")")
e("{")
e("    .shared .align 4 .b8 sh[32];")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<20>;")
e("    .reg .pred %p<8>;")
e("    ld.param.u32 %r0, [n];")
e("    mov.u32 %r1, %tid.x;")
e("    shr.u32 %r2, %r1, 5;")
e("    and.b32 %r3, %r1, 31;")
e("    ld.param.u64 %rd0, [x_ptr];")
e("    ld.param.u64 %rd1, [a_ptr];")
e("    ld.param.u64 %rd2, [w_ptr];")
e("    ld.param.u64 %rd7, [o_ptr];")
e("    mov.f32 %f0, 0f00000000;")
e("    mov.u32 %r4, %r1;")
e("ARL:")
e("    setp.ge.u32 %p0, %r4, %r0;")
e("    @%p0 bra ARD;")
e("    mul.wide.u32 %rd3, %r4, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    add.s64 %rd5, %rd1, %rd3;")
e("    ld.global.f32 %f1, [%rd4];")
e("    ld.global.f32 %f9, [%rd5];")
e("    add.f32 %f1, %f1, %f9;")
e("    st.global.f32 [%rd4], %f1;")
e("    fma.rn.f32 %f0, %f1, %f1, %f0;")
e("    add.u32 %r4, %r4, 256;")
e("    bra ARL;")
e("ARD:")
bfly(0, 2, 10, 11)
e("    setp.eq.u32 %p1, %r3, 0;")
e("    mov.u32 %r5, sh;")
e("    mad.lo.u32 %r6, %r2, 4, %r5;")
e("    @%p1 st.shared.f32 [%r6], %f0;")
e("    bar.sync 0;")
e("    setp.ne.u32 %p2, %r2, 0;")
e("    @%p2 bra ARW;")
e("    mov.f32 %f3, 0f00000000;")
e("    mad.lo.u32 %r6, %r3, 4, %r5;")
e("    setp.lt.u32 %p3, %r3, 8;")
e("    @%p3 ld.shared.f32 %f3, [%r6];")
bfly(3, 2, 10, 11)
e("    setp.eq.u32 %p4, %r3, 0;")
e("    mov.u32 %r7, sh;")
e("    @%p4 st.shared.f32 [%r7], %f3;")
e("ARW:")
e("    bar.sync 0;")
e("    mov.u32 %r8, sh;")
e("    ld.shared.f32 %f4, [%r8];")
e("    cvt.rn.f32.u32 %f5, %r0;")
e("    div.rn.f32 %f6, %f4, %f5;")
e("    ld.param.f32 %f7, [eps];")
e("    add.f32 %f6, %f6, %f7;")
e("    rsqrt.approx.f32 %f6, %f6;")
e("    mov.u32 %r9, %r1;")
e("ARL2:")
e("    setp.ge.u32 %p5, %r9, %r0;")
e("    @%p5 bra ARD2;")
e("    mul.wide.u32 %rd3, %r9, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    add.s64 %rd5, %rd2, %rd3;")
e("    add.s64 %rd6, %rd7, %rd3;")
e("    ld.global.f32 %f8, [%rd4];")
e("    ld.global.f32 %f10, [%rd5];")
e("    mul.f32 %f8, %f8, %f6;")
e("    mul.f32 %f8, %f8, %f10;")
e("    st.global.f32 [%rd6], %f8;")
e("    add.u32 %r9, %r9, 256;")
e("    bra ARL2;")
e("ARD2:")
e("    ret;")
e("}")
e("")


# ------------------------------------------------------------ conv_silu -----
e(".visible .entry conv_silu(")
e("    .param .u64 o_ptr,")
e("    .param .u64 x_ptr,")
e("    .param .u64 w_ptr,")
e("    .param .u64 h_ptr,")
e("    .param .u32 cd,")
e("    .param .u32 ntok,")
e("    .param .u64 xstride,")
e("    .param .u64 ostride")
e(")")
e("{")
e("    .reg .u32 %r<24>;")
e("    .reg .u64 %rd<24>;")
e("    .reg .f32 %f<16>;")
e("    .reg .pred %p<4>;")
e("    ld.param.u32 %r0, [cd];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    shl.b32 %r2, %r2, 8;")
e("    add.u32 %r1, %r1, %r2;")
e("    setp.ge.u32 %p0, %r1, %r0;")
e("    @%p0 bra CVD;")
e("    ld.param.u64 %rd0, [o_ptr];")
e("    ld.param.u64 %rd1, [x_ptr];")
e("    ld.param.u64 %rd2, [w_ptr];")
e("    ld.param.u64 %rd3, [h_ptr];")
e("    ld.param.u32 %r10, [ntok];")
e("    ld.param.u64 %rd20, [xstride];")
e("    ld.param.u64 %rd21, [ostride];")
e("    mul.wide.u32 %rd4, %r1, 4;")
e("    add.s64 %rd7, %rd3, %rd4;")
e("    mul.wide.u32 %rd8, %r0, 4;")
e("    add.s64 %rd9, %rd7, %rd8;")
e("    add.s64 %rd10, %rd9, %rd8;")
e("    ld.global.f32 %f1, [%rd7];")
e("    ld.global.f32 %f2, [%rd9];")
e("    ld.global.f32 %f3, [%rd10];")
e("    mul.lo.u32 %r3, %r1, 4;")
e("    mul.wide.u32 %rd11, %r3, 4;")
e("    add.s64 %rd12, %rd2, %rd11;")
e("    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd12];")
e("    add.s64 %rd5, %rd1, %rd4;")
e("    add.s64 %rd6, %rd0, %rd4;")
e("    mov.u32 %r13, 0;")
e("CVT:")
e("    ld.global.f32 %f0, [%rd5];")
e("    mul.f32 %f8, %f1, %f4;")
e("    fma.rn.f32 %f8, %f2, %f5, %f8;")
e("    fma.rn.f32 %f8, %f3, %f6, %f8;")
e("    fma.rn.f32 %f8, %f0, %f7, %f8;")
e("    neg.f32 %f9, %f8;")
e("    mul.f32 %f9, %f9, 0f3FB8AA3B;")   # log2(e)
e("    ex2.approx.f32 %f9, %f9;")
e("    add.f32 %f9, %f9, 0f3F800000;")   # 1 + exp(-x)
e("    div.rn.f32 %f10, %f8, %f9;")      # silu
e("    st.global.f32 [%rd6], %f10;")
e("    mov.f32 %f1, %f2;")
e("    mov.f32 %f2, %f3;")
e("    mov.f32 %f3, %f0;")
e("    add.s64 %rd5, %rd5, %rd20;")
e("    add.s64 %rd6, %rd6, %rd21;")
e("    add.u32 %r13, %r13, 1;")
e("    setp.lt.u32 %p1, %r13, %r10;")
e("    @%p1 bra CVT;")
e("    st.global.f32 [%rd7], %f1;")
e("    st.global.f32 [%rd9], %f2;")
e("    st.global.f32 [%rd10], %f3;")
e("CVD:")
e("    ret;")
e("}")
e("")


# ------------------------------------------------------------- gdn_prep -----
e(".visible .entry gdn_prep(")
e("    .param .u64 wa,")
e("    .param .u64 wb,")
e("    .param .u64 x,")
e("    .param .u64 dt,")
e("    .param .u64 sa,")
e("    .param .u64 decay,")
e("    .param .u64 bt,")
e("    .param .u32 m,")
e("    .param .u32 k,")
e("    .param .u64 xstride,")
e("    .param .u64 dstride")
e(")")
e("{")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<24>;")
e("    .reg .f32 %f<32>;")
e("    .reg .pred %p<8>;")
e("    ld.param.u32 %r0, [k];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    ld.param.u64 %rd0, [wa];")
e("    ld.param.u64 %rd1, [wb];")
e("    ld.param.u64 %rd2, [x];")
e("    mov.u32 %r26, %ctaid.y;")
e("    ld.param.u64 %rd16, [xstride];")
e("    cvt.u64.u32 %rd17, %r26;")
e("    mul.lo.s64 %rd17, %rd17, %rd16;")
e("    add.s64 %rd2, %rd2, %rd17;")
e("    mul.lo.u32 %r3, %r2, %r0;")
e("    add.u32 %r4, %r3, %r1;")
e("    mul.wide.u32 %rd3, %r4, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    add.s64 %rd5, %rd1, %rd3;")
e("    mov.f32 %f0, 0f00000000;")
e("    mov.f32 %f1, 0f00000000;")
e("    mov.u32 %r5, %r1;")
e("GPL:")
e("    setp.ge.u32 %p0, %r5, %r0;")
e("    @%p0 bra GPD;")
e("    mul.wide.u32 %rd6, %r5, 4;")
e("    add.s64 %rd7, %rd2, %rd6;")
e("    mul.wide.u32 %rd8, %r3, 4;")
e("    add.s64 %rd8, %rd8, %rd6;")
e("    add.s64 %rd9, %rd0, %rd8;")
e("    add.s64 %rd10, %rd1, %rd8;")
e("    ld.global.f32 %f2, [%rd7];")
e("    ld.global.f32 %f3, [%rd9];")
e("    ld.global.f32 %f4, [%rd10];")
e("    fma.rn.f32 %f0, %f2, %f3, %f0;")
e("    fma.rn.f32 %f1, %f2, %f4, %f1;")
e("    add.u32 %r5, %r5, 32;")
e("    bra GPL;")
e("GPD:")
bfly(0, 5, 20, 21)
bfly(1, 5, 20, 21)
e("    setp.eq.u32 %p1, %r1, 0;")
e("    @!%p1 bra GPE;")
e("    mul.wide.u32 %rd11, %r2, 4;")
e("    ld.param.u64 %rd12, [dt];")
e("    add.s64 %rd12, %rd12, %rd11;")
e("    ld.global.f32 %f6, [%rd12];")
e("    add.f32 %f6, %f6, %f0;")                # a = alpha + dt
e("    mov.f32 %f7, %f6;")
e("    setp.gt.f32 %p2, %f6, 0f41A00000;")     # 20.0
e("    @%p2 bra GPS;")
e("    mul.f32 %f8, %f6, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f8, %f8;")
e("    add.f32 %f8, %f8, 0f3F800000;")
e("    lg2.approx.f32 %f8, %f8;")
e("    mul.f32 %f7, %f8, 0f3F317218;")         # ln 2
e("GPS:")
e("    ld.param.u64 %rd13, [sa];")
e("    add.s64 %rd13, %rd13, %rd11;")
e("    ld.global.f32 %f9, [%rd13];")
e("    mul.f32 %f7, %f7, %f9;")                # softplus(alpha+dt) * ssm_a
e("    mul.f32 %f7, %f7, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f7, %f7;")              # decay = exp(softplus(x) * ssm_a)
e("    ld.param.u64 %rd14, [decay];")
e("    add.s64 %rd14, %rd14, %rd11;")
e("    ld.param.u64 %rd18, [dstride];")
e("    cvt.u64.u32 %rd19, %r26;")
e("    mul.lo.s64 %rd19, %rd19, %rd18;")
e("    add.s64 %rd14, %rd14, %rd19;")
e("    st.global.f32 [%rd14], %f7;")
e("    neg.f32 %f10, %f1;")
e("    mul.f32 %f10, %f10, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f10, %f10;")
e("    add.f32 %f10, %f10, 0f3F800000;")
e("    div.rn.f32 %f10, 0f3F800000, %f10;")   # sigmoid(beta)
e("    ld.param.u64 %rd15, [bt];")
e("    add.s64 %rd15, %rd15, %rd11;")
e("    add.s64 %rd15, %rd15, %rd19;")
e("    st.global.f32 [%rd15], %f10;")
e("GPE:")
e("    ret;")
e("}")
e("")


# ------------------------------------------------- gdn_conv_prep (decode) ---
# conv_silu and gdn_prep in one launch. They are independent (conv reads the
# qkv projection, prep reads the normed input), so the fused kernel runs
# gdn_prep in warps whose head index (8*ctaid.x + warp) < m, then runs
# conv_silu across all 256 threads per CTA. Each warp executes gdn_prep's
# 32-lane arithmetic unchanged, so both outputs are bit-identical to running
# the two kernels separately.
def _entry_body(name):
    i = L.index(f".visible .entry {name}(")
    j = L.index("{", i)
    k = L.index("}", j)
    return L[j + 1:k]

def _fuse_rename(line):
    line = re.sub(r"%rd(\d+)", lambda m: "%rd" + str(int(m.group(1)) + 32), line)
    line = re.sub(r"%r(\d+)", lambda m: "%r" + str(int(m.group(1)) + 32), line)
    line = re.sub(r"%f(\d+)", lambda m: "%f" + str(int(m.group(1)) + 16), line)
    line = re.sub(r"%p(\d+)", lambda m: "%p" + str(int(m.group(1)) + 4), line)
    line = re.sub(r"\bxstride\b", "pxstride", line)
    line = re.sub(r"\bGP([LDSE])\b", r"PP\1", line)
    return line

_conv_body = [l for l in _entry_body("conv_silu") if not l.strip().startswith(".reg")]
_prep_raw = _entry_body("gdn_prep")
_prep_body = []
for l in _prep_raw:
    if l.strip().startswith(".reg") or l.strip() == "ret;":
        continue
    if l.strip() in ("mov.u32 %r1, %tid.x;", "mov.u32 %r2, %ctaid.x;"):
        continue
    _prep_body.append(_fuse_rename(l))
# The GPE label (lane-0 skip target and end of the prep section) becomes PGE.
_prep_body = [l.replace("PPE:", "PGE:").replace("bra PPE;", "bra PGE;") for l in _prep_body]
_head = [
    "    mov.u32 %r79, %tid.x;",
    "    shr.u32 %r78, %r79, 5;",
    "    and.b32 %r33, %r79, 31;",            # lane (was %r1 in gdn_prep)
    "    mov.u32 %r34, %ctaid.x;",
    "    shl.b32 %r34, %r34, 3;",
    "    add.u32 %r34, %r34, %r78;",          # head = 8*ctaid.x + warp (was %r2)
    "    ld.param.u32 %r77, [m];",
    "    setp.ge.u32 %p15, %r34, %r77;",
    "    @%p15 bra PGE;",
]
_fused = [".visible .entry gdn_conv_prep("]
for p in [".param .u64 o_ptr,", ".param .u64 x_ptr,", ".param .u64 w_ptr,", ".param .u64 h_ptr,",
          ".param .u32 cd,", ".param .u32 ntok,", ".param .u64 xstride,", ".param .u64 ostride,",
          ".param .u64 wa,", ".param .u64 wb,", ".param .u64 x,", ".param .u64 dt,",
          ".param .u64 sa,", ".param .u64 decay,", ".param .u64 bt,", ".param .u32 m,",
          ".param .u32 k,", ".param .u64 pxstride,", ".param .u64 dstride"]:
    _fused.append("    " + p)
_fused[-1] = _fused[-1].rstrip(",")
_fused.extend([
    ")",
    "{",
    "    .reg .u32 %r<80>;",
    "    .reg .u64 %rd<64>;",
    "    .reg .f32 %f<64>;",
    "    .reg .pred %p<16>;",
])
_fused += _head
_fused += _prep_body
_fused += _conv_body
_fused.extend(["}", ""])
L.extend(_fused)


# --------------------------------------------------------- gated_rmsnorm ----
e(".visible .entry gated_rmsnorm(")
e("    .param .u64 o_ptr,")
e("    .param .u64 z_ptr,")
e("    .param .u64 w_ptr,")
e("    .param .u32 hd,")
e("    .param .f32 eps,")
e("    .param .u64 ostride,")
e("    .param .u64 zstride")
e(")")
e("{")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<20>;")
e("    .reg .pred %p<8>;")
e("    ld.param.u32 %r0, [hd];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    mul.lo.u32 %r3, %r2, %r0;")
e("    ld.param.u64 %rd0, [o_ptr];")
e("    ld.param.u64 %rd1, [z_ptr];")
e("    ld.param.u64 %rd2, [w_ptr];")
e("    mov.u32 %r8, %ctaid.y;")
e("    ld.param.u64 %rd8, [ostride];")
e("    ld.param.u64 %rd9, [zstride];")
e("    cvt.u64.u32 %rd10, %r8;")
e("    mul.lo.s64 %rd10, %rd10, %rd8;")
e("    cvt.u64.u32 %rd11, %r8;")
e("    mul.lo.s64 %rd11, %rd11, %rd9;")
e("    add.s64 %rd0, %rd0, %rd10;")
e("    add.s64 %rd1, %rd1, %rd11;")
e("    mov.f32 %f0, 0f00000000;")
e("    mov.u32 %r4, %r1;")
e("GRL:")
e("    setp.ge.u32 %p0, %r4, %r0;")
e("    @%p0 bra GRD;")
e("    add.u32 %r5, %r3, %r4;")
e("    mul.wide.u32 %rd3, %r5, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    ld.global.f32 %f1, [%rd4];")
e("    fma.rn.f32 %f0, %f1, %f1, %f0;")
e("    add.u32 %r4, %r4, 32;")
e("    bra GRL;")
e("GRD:")
bfly(0, 2, 10, 11)
e("    cvt.rn.f32.u32 %f3, %r0;")
e("    div.rn.f32 %f3, %f0, %f3;")
e("    ld.param.f32 %f4, [eps];")
e("    add.f32 %f3, %f3, %f4;")
e("    rsqrt.approx.f32 %f3, %f3;")
e("    mov.u32 %r6, %r1;")
e("GRL2:")
e("    setp.ge.u32 %p1, %r6, %r0;")
e("    @%p1 bra GRD2;")
e("    add.u32 %r7, %r3, %r6;")
e("    mul.wide.u32 %rd3, %r7, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    add.s64 %rd5, %rd1, %rd3;")
e("    mul.wide.u32 %rd6, %r6, 4;")
e("    add.s64 %rd7, %rd2, %rd6;")
e("    ld.global.f32 %f5, [%rd4];")
e("    ld.global.f32 %f6, [%rd5];")
e("    ld.global.f32 %f7, [%rd7];")
e("    mul.f32 %f5, %f5, %f3;")
e("    mul.f32 %f5, %f5, %f7;")
e("    neg.f32 %f8, %f6;")
e("    mul.f32 %f8, %f8, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f8, %f8;")
e("    add.f32 %f8, %f8, 0f3F800000;")
e("    div.rn.f32 %f8, %f6, %f8;")
e("    mul.f32 %f5, %f5, %f8;")
e("    st.global.f32 [%rd4], %f5;")
e("    add.u32 %r6, %r6, 32;")
e("    bra GRL2;")
e("GRD2:")
e("    ret;")
e("}")
e("")


# ------------------------------------------------------------- silu_mul -----
e(".visible .entry silu_mul(")
e("    .param .u64 fg_ptr,")
e("    .param .u64 fu_ptr,")
e("    .param .u32 n")
e(")")
e("{")
e("    .reg .u32 %r<16>;")
e("    .reg .u64 %rd<8>;")
e("    .reg .f32 %f<12>;")
e("    .reg .pred %p<4>;")
e("    ld.param.u32 %r0, [n];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    shl.b32 %r2, %r2, 8;")
e("    add.u32 %r1, %r1, %r2;")
e("    setp.ge.u32 %p0, %r1, %r0;")
e("    @%p0 bra SMD;")
e("    ld.param.u64 %rd0, [fg_ptr];")
e("    ld.param.u64 %rd1, [fu_ptr];")
e("    mul.wide.u32 %rd2, %r1, 4;")
e("    add.s64 %rd3, %rd0, %rd2;")
e("    add.s64 %rd4, %rd1, %rd2;")
e("    ld.global.f32 %f0, [%rd3];")
e("    ld.global.f32 %f1, [%rd4];")
e("    neg.f32 %f2, %f0;")
e("    mul.f32 %f2, %f2, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f2, %f2;")
e("    add.f32 %f2, %f2, 0f3F800000;")
e("    div.rn.f32 %f3, %f0, %f2;")
e("    mul.f32 %f3, %f3, %f1;")
e("    st.global.f32 [%rd3], %f3;")
e("SMD:")
e("    ret;")
e("}")
e("")


# ------------------------------------------------------------------ add -----
e(".visible .entry vadd(")
e("    .param .u64 d_ptr,")
e("    .param .u64 a_ptr,")
e("    .param .u64 b_ptr,")
e("    .param .u32 n")
e(")")
e("{")
e("    .reg .u32 %r<16>;")
e("    .reg .u64 %rd<8>;")
e("    .reg .f32 %f<4>;")
e("    .reg .pred %p<4>;")
e("    ld.param.u32 %r0, [n];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    shl.b32 %r2, %r2, 8;")
e("    add.u32 %r1, %r1, %r2;")
e("    setp.ge.u32 %p0, %r1, %r0;")
e("    @%p0 bra VAD;")
e("    ld.param.u64 %rd0, [d_ptr];")
e("    ld.param.u64 %rd1, [a_ptr];")
e("    ld.param.u64 %rd2, [b_ptr];")
e("    mul.wide.u32 %rd3, %r1, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    add.s64 %rd5, %rd1, %rd3;")
e("    add.s64 %rd6, %rd2, %rd3;")
e("    ld.global.f32 %f0, [%rd5];")
e("    ld.global.f32 %f1, [%rd6];")
e("    add.f32 %f0, %f0, %f1;")
e("    st.global.f32 [%rd4], %f0;")
e("VAD:")
e("    ret;")
e("}")
e("")

# ------------------------------------------------------------ attn_prep ------
# One block per q head (first nhead blocks) and per kv head (next nkv blocks).
# q blocks: per-head rmsnorm with q_norm, then RoPE (NEOX), in place.
# kv blocks: same for k with k_norm, result written into the KV cache at `pos`;
#            the matching v row is copied into the cache untouched.
e(".visible .entry attn_prep(")
e("    .param .u64 q_ptr,")
e("    .param .u64 k_ptr,")
e("    .param .u64 v_ptr,")
e("    .param .u64 kc_ptr,")
e("    .param .u64 vc_ptr,")
e("    .param .u64 qwn_ptr,")
e("    .param .u64 kwn_ptr,")
e("    .param .u64 rope_ptr,")
e("    .param .u64 pos_ptr,")
e("    .param .u64 mpos_ptr,")
e("    .param .u32 s0,")
e("    .param .u32 s1,")
e("    .param .u32 s2,")
e("    .param .u32 hd,")
e("    .param .u32 nrot,")
e("    .param .u32 nhead,")
e("    .param .u32 nkv,")
e("    .param .f32 eps")
e(")")
e("{")
e("    .shared .align 4 .f32 sh[1024];")
e("    .shared .align 4 .f32 red[32];")
e("    .reg .u32 %r<48>;")
e("    .reg .u64 %rd<48>;")
e("    .reg .f32 %f<32>;")
e("    .reg .b16 %rs<4>;")
e("    .reg .pred %p<16>;")
e("    .reg .u32 %mx<8>;")
e("    .reg .u64 %mxd<2>;")
e("    .reg .pred %mxp<8>;")
e("    ld.param.u32 %r0, [hd];")
e("    ld.param.u32 %r1, [nrot];")
e("    ld.param.u32 %r2, [nhead];")
e("    ld.param.u32 %r3, [nkv];")
e("    ld.param.u64 %rd32, [pos_ptr];")
e("    ld.global.u32 %r4, [%rd32];")
e("    mov.u32 %r5, %tid.x;")
e("    mov.u32 %r6, %ctaid.x;")
e("    shr.u32 %r7, %r5, 5;")
e("    and.b32 %r8, %r5, 31;")
e("    setp.ge.u32 %p12, %r6, %r2;")      # p12: this block is a KV head (f16 store)
e("    setp.ge.u32 %p0, %r6, %r2;")
e("    @%p0 bra APK;")
# ---- q head: x = q + hh*hd*2, weight = q_norm, dst = same
e("    ld.param.u64 %rd0, [q_ptr];")
e("    mul.lo.u32 %r9, %r6, %r0;")
e("    add.u32 %r9, %r9, %r9;")
e("    mul.wide.u32 %rd1, %r9, 4;")
e("    add.s64 %rd2, %rd0, %rd1;")
e("    ld.param.u64 %rd3, [qwn_ptr];")
e("    add.s64 %rd4, %rd2, 0;")
e("    bra APRMS;")
e("APK:")
# ---- kv head: hh = block - nhead
e("    ld.param.u64 %rd5, [k_ptr];")
e("    sub.u32 %r10, %r6, %r2;")
e("    mul.lo.u32 %r11, %r10, %r0;")
e("    mul.wide.u32 %rd6, %r11, 4;")
e("    add.s64 %rd2, %rd5, %rd6;")
e("    ld.param.u64 %rd3, [kwn_ptr];")
e("    mul.lo.u32 %r12, %r4, %r3;")
e("    add.u32 %r12, %r12, %r10;")
e("    mul.lo.u32 %r12, %r12, %r0;")
e("    mul.wide.u32 %rd7, %r12, 2;")
e("    ld.param.u64 %rd8, [kc_ptr];")
e("    add.s64 %rd4, %rd8, %rd7;")
e("APRMS:")
e("    mov.f32 %f0, 0f00000000;")
e("    mov.u32 %r13, %r5;")
e("APL:")
e("    setp.ge.u32 %p1, %r13, %r0;")
e("    @%p1 bra APD;")
e("    mul.wide.u32 %rd9, %r13, 4;")
e("    add.s64 %rd10, %rd2, %rd9;")
e("    ld.global.f32 %f1, [%rd10];")
e("    fma.rn.f32 %f0, %f1, %f1, %f0;")
e("    add.u32 %r13, %r13, 256;")
e("    bra APL;")
e("APD:")
bfly(0, 2, 40, 41)
e("    setp.eq.u32 %p2, %r8, 0;")
e("    mov.u32 %r14, red;")
e("    mad.lo.u32 %r15, %r7, 4, %r14;")
e("    @%p2 st.shared.f32 [%r15], %f0;")
e("    bar.sync 0;")
e("    setp.ne.u32 %p3, %r7, 0;")
e("    @%p3 bra APW;")
e("    mov.f32 %f3, 0f00000000;")
e("    mad.lo.u32 %r15, %r8, 4, %r14;")
e("    setp.lt.u32 %p4, %r8, 8;")
e("    @%p4 ld.shared.f32 %f3, [%r15];")
bfly(3, 2, 40, 41)
e("    setp.eq.u32 %p5, %r8, 0;")
e("    @%p5 st.shared.f32 [%r14], %f3;")
e("APW:")
e("    bar.sync 0;")
e("    mov.u32 %r16, red;")
e("    ld.shared.f32 %f4, [%r16];")
e("    cvt.rn.f32.u32 %f5, %r0;")
e("    div.rn.f32 %f6, %f4, %f5;")
e("    ld.param.f32 %f7, [eps];")
e("    add.f32 %f6, %f6, %f7;")
e("    rsqrt.approx.f32 %f6, %f6;")
e("    mov.u32 %r17, %r5;")
e("APN:")
e("    setp.ge.u32 %p6, %r17, %r0;")
e("    @%p6 bra APND;")
e("    mul.wide.u32 %rd9, %r17, 4;")
e("    add.s64 %rd10, %rd2, %rd9;")
e("    add.s64 %rd11, %rd3, %rd9;")
e("    ld.global.f32 %f8, [%rd10];")
e("    ld.global.f32 %f9, [%rd11];")
e("    mul.f32 %f8, %f8, %f6;")
e("    mul.f32 %f8, %f8, %f9;")
e("    mov.u32 %r19, sh;")
e("    mad.lo.u32 %r18, %r17, 4, %r19;")
e("    st.shared.f32 [%r18], %f8;")
e("    add.u32 %r17, %r17, 256;")
e("    bra APN;")
e("APND:")
e("    bar.sync 0;")
e("    shr.u32 %r20, %r1, 1;")
e("    mov.u32 %r21, %r5;")
e("APR:")
e("    setp.ge.u32 %p7, %r21, %r0;")
e("    @%p7 bra APRD;")
e("    setp.lt.u32 %p8, %r21, %r20;")
e("    @!%p8 bra APCOPY;")
e("    mov.u32 %r22, sh;")
e("    mad.lo.u32 %r23, %r21, 4, %r22;")
e("    ld.shared.f32 %f10, [%r23];")
e("    add.u32 %r24, %r21, %r20;")
e("    mad.lo.u32 %r25, %r24, 4, %r22;")
e("    ld.shared.f32 %f11, [%r25];")
e("    ld.param.u64 %rd14, [rope_ptr];")
mrope_sel("AP")
e("    mul.lo.u32 %r26, %mx4, %r1;")
e("    add.u32 %r26, %r26, %r21;")
e("    mul.wide.u32 %rd15, %r26, 4;")
e("    add.s64 %rd16, %rd14, %rd15;")
e("    ld.global.f32 %f12, [%rd16];")
e("    add.u32 %r28, %r26, %r20;")
e("    mul.wide.u32 %rd17, %r28, 4;")
e("    add.s64 %rd18, %rd14, %rd17;")
e("    ld.global.f32 %f13, [%rd18];")
e("    mul.f32 %f14, %f10, %f12;")
e("    mul.f32 %f15, %f11, %f13;")
e("    sub.f32 %f14, %f14, %f15;")
e("    mul.f32 %f15, %f10, %f13;")
e("    mul.f32 %f16, %f11, %f12;")
e("    add.f32 %f15, %f15, %f16;")
e("    mul.wide.u32 %rd19, %r21, 4;")
e("    @%p12 mul.wide.u32 %rd19, %r21, 2;")
e("    add.s64 %rd20, %rd4, %rd19;")
e("    cvt.rn.f16.f32 %rs1, %f14;")
e("    @%p12 st.global.u16 [%rd20], %rs1;")
e("    @!%p12 st.global.f32 [%rd20], %f14;")
e("    mul.wide.u32 %rd21, %r24, 4;")
e("    @%p12 mul.wide.u32 %rd21, %r24, 2;")
e("    add.s64 %rd22, %rd4, %rd21;")
e("    cvt.rn.f16.f32 %rs2, %f15;")
e("    @%p12 st.global.u16 [%rd22], %rs2;")
e("    @!%p12 st.global.f32 [%rd22], %f15;")
e("    bra APNEXT;")
e("APCOPY:")
e("    setp.lt.u32 %p9, %r21, %r1;")
e("    @%p9 bra APNEXT;")
e("    mov.u32 %r22, sh;")
e("    mad.lo.u32 %r23, %r21, 4, %r22;")
e("    ld.shared.f32 %f10, [%r23];")
e("    mul.wide.u32 %rd19, %r21, 4;")
e("    @%p12 mul.wide.u32 %rd19, %r21, 2;")
e("    add.s64 %rd20, %rd4, %rd19;")
e("    cvt.rn.f16.f32 %rs1, %f10;")
e("    @%p12 st.global.u16 [%rd20], %rs1;")
e("    @!%p12 st.global.f32 [%rd20], %f10;")
e("APNEXT:")
e("    add.u32 %r21, %r21, 256;")
e("    bra APR;")
e("APRD:")
# ---- kv blocks also copy v into the cache
e("    setp.lt.u32 %p10, %r6, %r2;")
e("    @%p10 bra APEND;")
e("    sub.u32 %r10, %r6, %r2;")
e("    ld.param.u64 %rd23, [v_ptr];")
e("    mul.lo.u32 %r11, %r10, %r0;")
e("    mul.wide.u32 %rd24, %r11, 4;")
e("    add.s64 %rd25, %rd23, %rd24;")
e("    mul.lo.u32 %r12, %r4, %r3;")
e("    add.u32 %r12, %r12, %r10;")
e("    mul.lo.u32 %r12, %r12, %r0;")
e("    mul.wide.u32 %rd26, %r12, 2;")
e("    ld.param.u64 %rd27, [vc_ptr];")
e("    add.s64 %rd28, %rd27, %rd26;")
e("    mov.u32 %r29, %r5;")
e("APV:")
e("    setp.ge.u32 %p11, %r29, %r0;")
e("    @%p11 bra APEND;")
e("    mul.wide.u32 %rd29, %r29, 4;")
e("    mul.wide.u32 %rd33, %r29, 2;")
e("    add.s64 %rd30, %rd25, %rd29;")
e("    add.s64 %rd31, %rd28, %rd33;")
e("    ld.global.f32 %f17, [%rd30];")
e("    cvt.rn.f16.f32 %rs1, %f17;")
e("    st.global.u16 [%rd31], %rs1;")
e("    add.u32 %r29, %r29, 256;")
e("    bra APV;")
e("APEND:")
e("    ret;")
e("}")
e("")


# ---------------------------------------------------------- attn_decode ------
# One warp per query head. Scores live in dynamic shared memory (8 warps).
# out[hh] = gate_act(gate) * softmax(q.K^T / sqrt(hd)) V  (gate_type: 0 sigmoid, 1 swish)
e(".visible .entry attn_decode(")
e("    .param .u64 q_ptr,")
e("    .param .u64 kc_ptr,")
e("    .param .u64 vc_ptr,")
e("    .param .u64 out_ptr,")
e("    .param .u64 sc_ptr,")
e("    .param .u64 pos_ptr,")
e("    .param .u32 hd,")
e("    .param .u32 nkv,")
e("    .param .u32 rep,")
e("    .param .u32 nhead,")
e("    .param .u32 smax,")
e("    .param .f32 scale,")
e("    .param .u32 gate_type")
e(")")
e("{")
e("    .reg .u32 %r<48>;")
e("    .reg .u64 %rd<48>;")
e("    .reg .f32 %f<48>;")
e("    .reg .b16 %rs<4>;")
e("    .reg .pred %p<16>;")
e("    .reg .u32 %gt;")
e("    .reg .pred %psw;")
e("    ld.param.u32 %gt, [gate_type];")
e("    setp.eq.u32 %psw, %gt, 1;")
e("    ld.param.u32 %r0, [hd];")
e("    ld.param.u32 %r1, [nkv];")
e("    ld.param.u32 %r2, [rep];")
e("    ld.param.u32 %r3, [nhead];")
e("    ld.param.u64 %rd32, [pos_ptr];")
e("    ld.global.u32 %r4, [%rd32];")
e("    mov.u32 %r5, %tid.x;")
e("    mov.u32 %r6, %ctaid.x;")
e("    shr.u32 %r8, %r5, 5;")
e("    and.b32 %r9, %r5, 31;")
e("    mul.lo.u32 %r10, %r6, 8;")
e("    add.u32 %r10, %r10, %r8;")
e("    setp.lt.u32 %p0, %r10, %r3;")
e("    @%p0 bra ADVLD;")
e("    sub.u32 %r10, %r3, 1;")
e("ADVLD:")
e("    div.u32 %r11, %r10, %r2;")
e("    ld.param.u64 %rd0, [q_ptr];")
e("    mul.lo.u32 %r12, %r10, %r0;")
e("    add.u32 %r12, %r12, %r12;")
e("    mul.wide.u32 %rd1, %r12, 4;")
e("    add.s64 %rd2, %rd0, %rd1;")
e("    ld.param.u32 %r14, [smax];")
e("    mul.lo.u32 %r15, %r10, %r14;")   # per-head score row (r8 repeats across blocks)
e("    mul.lo.u32 %r15, %r15, 4;")
e("    ld.param.u64 %rd22, [sc_ptr];")
e("    add.s64 %rd23, %rd22, 0;")
e("    mov.u32 %r13, 0;")
e("    mul.wide.u32 %rd24, %r15, 1;")
e("    add.s64 %rd25, %rd22, %rd24;")
e("    mul.lo.u32 %r16, %r1, %r0;")
e("    mul.lo.u32 %r16, %r16, 2;")
e("    mul.lo.u32 %r17, %r11, %r0;")
e("    mul.wide.u32 %rd3, %r17, 2;")
e("    ld.param.u64 %rd4, [kc_ptr];")
e("    add.s64 %rd5, %rd4, %rd3;")
e("    ld.param.u64 %rd6, [vc_ptr];")
e("    add.s64 %rd7, %rd6, %rd3;")
e("    ld.param.f32 %f20, [scale];")
e("    mov.f32 %f1, 0fFF800000;")
e("    mov.u32 %r18, 0;")
e("ADL:")
e("    setp.gt.u32 %p1, %r18, %r4;")
e("    @%p1 bra ADD;")
e("    mul.wide.u32 %rd8, %r18, %r16;")
e("    add.s64 %rd9, %rd5, %rd8;")
e("    mov.f32 %f0, 0f00000000;")
e("    mov.u32 %r20, %r9;")
e("ADK:")
e("    setp.ge.u32 %p2, %r20, %r0;")
e("    @%p2 bra ADKD;")
e("    mul.wide.u32 %rd10, %r20, 4;")
e("    mul.wide.u32 %rd33, %r20, 2;")
e("    add.s64 %rd11, %rd2, %rd10;")
e("    add.s64 %rd12, %rd9, %rd33;")
e("    ld.global.f32 %f2, [%rd11];")
e("    ld.global.u16 %rs1, [%rd12];")
e("    cvt.f32.f16 %f3, %rs1;")
e("    fma.rn.f32 %f0, %f2, %f3, %f0;")
e("    add.u32 %r20, %r20, 32;")
e("    bra ADK;")
e("ADKD:")
bfly(0, 2, 30, 31)
e("    mul.f32 %f0, %f0, %f20;")
e("    setp.eq.u32 %p3, %r9, 0;")
e("    mul.wide.u32 %rd26, %r18, 4;")
e("    add.s64 %rd27, %rd25, %rd26;")
e("    @%p3 st.global.f32 [%rd27], %f0;")
e("    @%p3 max.f32 %f1, %f1, %f0;")
e("    add.u32 %r18, %r18, 1;")
e("    bra ADL;")
e("ADD:")
e("    shfl.sync.idx.b32 %f4, %f1, 0, 0x1f, 0xffffffff;")
e("    setp.eq.u32 %p4, %r9, 0;")
e("    mov.f32 %f7, 0f00000000;")
e("    @!%p4 bra ADEEND;")
e("    mov.f32 %f5, 0f00000000;")
e("    mov.u32 %r22, 0;")
e("ADEL:")
e("    setp.gt.u32 %p5, %r22, %r4;")
e("    @%p5 bra ADED;")
e("    mul.wide.u32 %rd28, %r22, 4;")
e("    add.s64 %rd29, %rd25, %rd28;")
e("    ld.global.f32 %f6, [%rd29];")
e("    sub.f32 %f6, %f6, %f4;")
e("    mul.f32 %f6, %f6, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f6, %f6;")
e("    st.global.f32 [%rd29], %f6;")
e("    add.f32 %f5, %f5, %f6;")
e("    add.u32 %r22, %r22, 1;")
e("    bra ADEL;")
e("ADED:")
e("    div.rn.f32 %f7, 0f3F800000, %f5;")
e("ADEEND:")
e("    bar.sync 0;")
e("    shfl.sync.idx.b32 %f8, %f7, 0, 0x1f, 0xffffffff;")
e("    mov.u32 %r24, %r9;")
e("ADV1:")
e("    setp.ge.u32 %p6, %r24, %r0;")
e("    @%p6 bra ADV1D;")
e("    mov.f32 %f10, 0f00000000;")
e("    mov.u32 %r25, 0;")
e("ADV2:")
e("    setp.gt.u32 %p7, %r25, %r4;")
e("    @%p7 bra ADV2D;")
e("    mul.wide.u32 %rd30, %r25, 4;")
e("    add.s64 %rd31, %rd25, %rd30;")
e("    ld.global.f32 %f11, [%rd31];")
e("    mul.f32 %f11, %f11, %f8;")
e("    mul.wide.u32 %rd13, %r25, %r16;")
e("    add.s64 %rd14, %rd7, %rd13;")
e("    mul.wide.u32 %rd15, %r24, 2;")
e("    add.s64 %rd16, %rd14, %rd15;")
e("    ld.global.u16 %rs2, [%rd16];")
e("    cvt.f32.f16 %f12, %rs2;")
e("    fma.rn.f32 %f10, %f11, %f12, %f10;")
e("    add.u32 %r25, %r25, 1;")
e("    bra ADV2;")
e("ADV2D:")
e("    add.u32 %r27, %r24, %r0;")
e("    mul.wide.u32 %rd17, %r27, 4;")
e("    add.s64 %rd18, %rd2, %rd17;")
e("    ld.global.f32 %f13, [%rd18];")
e("    neg.f32 %f14, %f13;")
e("    mul.f32 %f14, %f14, 0f3FB8AA3B;")
e("    ex2.approx.f32 %f14, %f14;")
e("    add.f32 %f14, %f14, 0f3F800000;")
e("    selp.f32 %f15, %f13, 0f3F800000, %psw;")
e("    div.rn.f32 %f15, %f15, %f14;")
e("    mul.f32 %f10, %f10, %f15;")
e("    ld.param.u64 %rd19, [out_ptr];")
e("    mul.lo.u32 %r28, %r10, %r0;")
e("    add.u32 %r28, %r28, %r24;")
e("    mul.wide.u32 %rd20, %r28, 4;")
e("    add.s64 %rd21, %rd19, %rd20;")
e("    @%p0 st.global.f32 [%rd21], %f10;")
e("    add.u32 %r24, %r24, 32;")
e("    bra ADV1;")
e("ADV1D:")
e("    ret;")
e("}")
e("")

# ---------------------------------------------------------- q8/q4 KV ------
# Separate-array KV layout (kc/ks/vc/vs) with a split-K decode. This is a
# direct port of the kernels that passed tests/test_attn_q8 in the snapshot;
# see docs/state.md 1.1 for the layout and the three split-K bugs fixed here.
# q6 K/V share the same quantise (one scale per 32 values) and pack layout;
# emit it once so K and V cannot drift apart.
# Shared PTX fragments: the 5-shuffle warp reduction and the q8/q6 V
# softmax/normalise/store tail were copied verbatim between kernels. Emitting
# them once keeps those paths from drifting.
_BF_SUM5 = r"""    mov.b32 %r40, %f0;
    shfl.sync.bfly.b32 %r41, %r40, 16, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f0, %f0, %f2;
    mov.b32 %r40, %f0;
    shfl.sync.bfly.b32 %r41, %r40, 8, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f0, %f0, %f2;
    mov.b32 %r40, %f0;
    shfl.sync.bfly.b32 %r41, %r40, 4, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f0, %f0, %f2;
    mov.b32 %r40, %f0;
    shfl.sync.bfly.b32 %r41, %r40, 2, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f0, %f0, %f2;
    mov.b32 %r40, %f0;
    shfl.sync.bfly.b32 %r41, %r40, 1, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f0, %f0, %f2;"""
_BF_MAX5 = r"""    mov.b32 %r40, %f20;
    shfl.sync.bfly.b32 %r41, %r40, 16, 0x1f, 0xffffffff;
    mov.b32 %f21, %r41;
    max.f32 %f20, %f20, %f21;
    mov.b32 %r40, %f20;
    shfl.sync.bfly.b32 %r41, %r40, 8, 0x1f, 0xffffffff;
    mov.b32 %f21, %r41;
    max.f32 %f20, %f20, %f21;
    mov.b32 %r40, %f20;
    shfl.sync.bfly.b32 %r41, %r40, 4, 0x1f, 0xffffffff;
    mov.b32 %f21, %r41;
    max.f32 %f20, %f20, %f21;
    mov.b32 %r40, %f20;
    shfl.sync.bfly.b32 %r41, %r40, 2, 0x1f, 0xffffffff;
    mov.b32 %f21, %r41;
    max.f32 %f20, %f20, %f21;
    mov.b32 %r40, %f20;
    shfl.sync.bfly.b32 %r41, %r40, 1, 0x1f, 0xffffffff;
    mov.b32 %f21, %r41;
    max.f32 %f20, %f20, %f21;"""
_ATTN_V4_TAIL = r"""    add.u32 %r27, %r24, %r0;
    mul.wide.u32 %rd42, %r27, 4;
    add.s64 %rd43, %rd2, %rd42;
    ld.global.v4.f32 {%f3, %f6, %f19, %f20}, [%rd43];
    neg.f32 %f21, %f3;
    mul.f32 %f21, %f21, 0f3FB8AA3B;
    ex2.approx.f32 %f21, %f21;
    add.f32 %f21, %f21, 0f3F800000;
    selp.f32 %f3, %f3, 0f3F800000, %psw;
    div.rn.f32 %f3, %f3, %f21;
    neg.f32 %f21, %f6;
    mul.f32 %f21, %f21, 0f3FB8AA3B;
    ex2.approx.f32 %f21, %f21;
    add.f32 %f21, %f21, 0f3F800000;
    selp.f32 %f6, %f6, 0f3F800000, %psw;
    div.rn.f32 %f6, %f6, %f21;
    neg.f32 %f21, %f19;
    mul.f32 %f21, %f21, 0f3FB8AA3B;
    ex2.approx.f32 %f21, %f21;
    add.f32 %f21, %f21, 0f3F800000;
    selp.f32 %f19, %f19, 0f3F800000, %psw;
    div.rn.f32 %f19, %f19, %f21;
    neg.f32 %f21, %f20;
    mul.f32 %f21, %f21, 0f3FB8AA3B;
    ex2.approx.f32 %f21, %f21;
    add.f32 %f21, %f21, 0f3F800000;
    selp.f32 %f20, %f20, 0f3F800000, %psw;
    div.rn.f32 %f20, %f20, %f21;
    mul.f32 %f10, %f10, %f3;
    mul.f32 %f15, %f15, %f6;
    mul.f32 %f17, %f17, %f19;
    mul.f32 %f18, %f18, %f20;
    ld.param.u64 %rd44, [out_ptr];
    add.s64 %rd44, %rd44, %rd52;
    mul.lo.u32 %r28, %r10, %r0;
    add.u32 %r28, %r28, %r24;
    mul.wide.u32 %rd45, %r28, 4;
    add.s64 %rd46, %rd44, %rd45;
    st.global.v4.f32 [%rd46], {%f10, %f15, %f17, %f18};
    add.u32 %r24, %r24, 128;
    bra LOOP;
"""
def _attn_v4_tail(loop_labels):
    return _ATTN_V4_TAIL.replace("LOOP", loop_labels).rstrip("\n")

_Q6_SCALE_HINT = "   // d = absmax/31"
_Q6_PACK_HINT = ("    // Pack without divergent shuffles: every lane builds both candidate\n"
                 "    // bytes (safe indices below 32), then only the right lanes store.\n")
_Q6_WRITE_BODY = r"""    abs.f32 %f30, %f29;
    mov.b32 %r52, %f30;
    shfl.sync.bfly.b32 %r53, %r52, 16, 0x1f, 0xffffffff;
    mov.b32 %f34, %r53;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r52, %f30;
    shfl.sync.bfly.b32 %r53, %r52, 8, 0x1f, 0xffffffff;
    mov.b32 %f34, %r53;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r52, %f30;
    shfl.sync.bfly.b32 %r53, %r52, 4, 0x1f, 0xffffffff;
    mov.b32 %f34, %r53;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r52, %f30;
    shfl.sync.bfly.b32 %r53, %r52, 2, 0x1f, 0xffffffff;
    mov.b32 %f34, %r53;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r52, %f30;
    shfl.sync.bfly.b32 %r53, %r52, 1, 0x1f, 0xffffffff;
    mov.b32 %f34, %r53;
    max.f32 %f30, %f30, %f34;
    div.rn.f32 %f31, %f30, 0f41F80000;SCALEHINT
    mul.wide.u32 %rd40, %r48, 4;
    ld.param.u64 %rd41, [SPTR];
    add.s64 %rd42, %rd41, %rd40;
    setp.eq.u32 %p16, %r8, 0;
    @%p16 st.global.f32 [%rd42], %f31;
    mov.f32 %f33, 0f3F800000;
    setp.eq.f32 %p17, %f31, 0f00000000;
    div.rn.f32 %f33, 0f3F800000, %f31;
    @%p17 mov.f32 %f33, 0f3F800000;
    mul.f32 %f27, %f29, %f33;
    cvt.rni.s32.f32 %s1, %f27;
    max.s32 %s1, %s1, -31;
    min.s32 %s1, %s1, 31;
    add.s32 %s1, %s1, 32;
    mov.u32 %r54, %s1;
PACKCOMMENT
    and.b32 %r55, %r8, 15;
    shl.b32 %r55, %r55, 1;
    shfl.sync.idx.b32 %r56, %r54, %r55, 0x1f, 0xffffffff;
    add.u32 %r57, %r55, 1;
    shfl.sync.idx.b32 %r58, %r54, %r57, 0x1f, 0xffffffff;
    and.b32 %r56, %r56, 15;
    and.b32 %r58, %r58, 15;
    shl.b32 %r58, %r58, 4;
    or.b32 %r56, %r56, %r58;
    and.b32 %r60, %r8, 7;
    shl.b32 %r55, %r60, 2;
    shfl.sync.idx.b32 %r61, %r54, %r55, 0x1f, 0xffffffff;
    add.u32 %r57, %r55, 1;
    shfl.sync.idx.b32 %r58, %r54, %r57, 0x1f, 0xffffffff;
    add.u32 %r57, %r55, 2;
    shfl.sync.idx.b32 %r62, %r54, %r57, 0x1f, 0xffffffff;
    add.u32 %r57, %r55, 3;
    shfl.sync.idx.b32 %r63, %r54, %r57, 0x1f, 0xffffffff;
    shr.u32 %r61, %r61, 4;
    and.b32 %r61, %r61, 3;
    shr.u32 %r58, %r58, 4;
    and.b32 %r58, %r58, 3;
    shl.b32 %r58, %r58, 2;
    or.b32 %r61, %r61, %r58;
    shr.u32 %r62, %r62, 4;
    and.b32 %r62, %r62, 3;
    shl.b32 %r62, %r62, 4;
    or.b32 %r61, %r61, %r62;
    shr.u32 %r63, %r63, 4;
    and.b32 %r63, %r63, 3;
    shl.b32 %r63, %r63, 6;
    or.b32 %r61, %r61, %r63;
    setp.lt.u32 %p18, %r8, 16;
    @!%p18 bra TAG_HI;
    shl.b32 %r59, %r7, 4;
    add.u32 %r59, %r59, %r8;
    add.u32 %r59, %r59, %r47;
    mul.wide.u32 %rd43, %r59, 1;
    ld.param.u64 %rd41, [PTR];
    add.s64 %rd43, %rd41, %rd43;
    st.global.u8 [%rd43], %r56;
    bra TAG_DONE;
TAG_HI:
    setp.ge.u32 %p19, %r8, 16;
    setp.lt.u32 %p2, %r8, 24;
    and.pred %p19, %p19, %p2;
    @!%p19 bra TAG_DONE;
    add.u32 %r60, %r8, -16;
    shl.b32 %r59, %r7, 3;
    add.u32 %r59, %r59, %r60;
    shr.u32 %r60, %r0, 1;
    add.u32 %r59, %r59, %r60;
    add.u32 %r59, %r59, %r47;
    mul.wide.u32 %rd43, %r59, 1;
    ld.param.u64 %rd41, [PTR];
    add.s64 %rd43, %rd41, %rd43;
    st.global.u8 [%rd43], %r61;
TAG_DONE:
"""
def _q6_write(sptr, tag, ptr, scale_hint, pack_hint):
    b = (_Q6_WRITE_BODY.replace("SPTR", sptr).replace("TAG", tag)
                           .replace("PTR", ptr).replace("SCALEHINT", scale_hint)
                           .replace("PACKCOMMENT\n", pack_hint))
    return b.rstrip("\n")

_Q8_SRC = r"""
// ---- q8 KV cache entries -------------------------------------------------
// K is always int8 with one f32 scale per (position, kv head). V is int8
// (vtype=0) or packed 4-bit +8 (vtype=1). Layouts:
//   kc: s8[pos*nkv*hd + kvh*hd + i]
//   ks: f32[pos*nkv + kvh]
//   vc: same as kc (q8), or u8[pos*(nkv*hd/2) + kvh*(hd/2) + i/2] (q4)
//   vs: f32[pos*nkv + kvh]

.visible .entry attn_prep_q8(
    .param .u64 q_ptr,
    .param .u64 k_ptr,
    .param .u64 v_ptr,
    .param .u64 kc_ptr,
    .param .u64 ks_ptr,
    .param .u64 vc_ptr,
    .param .u64 vs_ptr,
    .param .u64 qwn_ptr,
    .param .u64 kwn_ptr,
    .param .u64 rope_ptr,
    .param .u64 pos_ptr,
    .param .u64 mpos_ptr,
    .param .u32 s0,
    .param .u32 s1,
    .param .u32 s2,
    .param .u32 hd,
    .param .u32 nrot,
    .param .u32 nhead,
    .param .u32 nkv,
    .param .u32 vtype,
    .param .u32 ktype,
    .param .f32 eps
)
{
    .shared .align 4 .f32 sh[1024];
    .shared .align 4 .f32 red[32];
    .reg .u32 %r<64>;
    .reg .u64 %rd<64>;
    .reg .f32 %f<48>;
    .reg .s32 %s<8>;
    .reg .pred %p<24>;
    .reg .u32 %mx<8>;
    .reg .u64 %mxd<2>;
    .reg .pred %mxp<8>;

    ld.param.u32 %r0, [hd];
    ld.param.u32 %r1, [nrot];
    ld.param.u32 %r2, [nhead];
    ld.param.u32 %r3, [nkv];
    ld.param.u32 %r30, [vtype];
    ld.param.u32 %r31, [ktype];
    ld.param.u64 %rd32, [pos_ptr];
    ld.global.u32 %r4, [%rd32];
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %ctaid.x;
    shr.u32 %r7, %r5, 5;
    and.b32 %r8, %r5, 31;
    setp.ge.u32 %p12, %r6, %r2;
    setp.lt.u32 %p0, %r6, %r2;
    setp.ge.u32 %p14, %r30, 2;
    setp.eq.u32 %p15, %r31, 3;           // K is q6
    setp.eq.u32 %p16, %r30, 3;           // V is q6
    @%p0 bra PQ8_Q;
    // ---- K head block ----
    ld.param.u64 %rd5, [k_ptr];
    sub.u32 %r10, %r6, %r2;
    mul.lo.u32 %r11, %r10, %r0;
    mul.wide.u32 %rd6, %r11, 4;
    add.s64 %rd2, %rd5, %rd6;
    ld.param.u64 %rd3, [kwn_ptr];
    mul.lo.u32 %r12, %r4, %r3;
    add.u32 %r12, %r12, %r10;
    mul.lo.u32 %r12, %r12, %r0;
    mul.wide.u32 %rd7, %r12, 1;
    ld.param.u64 %rd8, [kc_ptr];
    add.s64 %rd4, %rd8, %rd7;
    bra PQ8_RMS;
PQ8_Q:
    ld.param.u64 %rd0, [q_ptr];
    mul.lo.u32 %r9, %r6, %r0;
    add.u32 %r9, %r9, %r9;
    mul.wide.u32 %rd1, %r9, 4;
    add.s64 %rd2, %rd0, %rd1;
    ld.param.u64 %rd3, [qwn_ptr];
    add.s64 %rd4, %rd2, 0;   // q is stored in place

PQ8_RMS:
    mov.f32 %f0, 0f00000000;
    mov.u32 %r13, %r5;
PQ8_L:
    setp.ge.u32 %p1, %r13, %r0;
    @%p1 bra PQ8_D;
    mul.wide.u32 %rd9, %r13, 4;
    add.s64 %rd10, %rd2, %rd9;
    ld.global.f32 %f1, [%rd10];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r13, %r13, 256;
    bra PQ8_L;
PQ8_D:
""" + _BF_SUM5 + r"""
    setp.eq.u32 %p2, %r8, 0;
    mov.u32 %r14, red;
    mad.lo.u32 %r15, %r7, 4, %r14;
    @%p2 st.shared.f32 [%r15], %f0;
    bar.sync 0;
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra PQ8_W;
    mov.f32 %f3, 0f00000000;
    mad.lo.u32 %r15, %r8, 4, %r14;
    setp.lt.u32 %p4, %r8, 8;
    @%p4 ld.shared.f32 %f3, [%r15];
    mov.b32 %r40, %f3;
    shfl.sync.bfly.b32 %r41, %r40, 16, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f3, %f3, %f2;
    mov.b32 %r40, %f3;
    shfl.sync.bfly.b32 %r41, %r40, 8, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f3, %f3, %f2;
    mov.b32 %r40, %f3;
    shfl.sync.bfly.b32 %r41, %r40, 4, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f3, %f3, %f2;
    mov.b32 %r40, %f3;
    shfl.sync.bfly.b32 %r41, %r40, 2, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f3, %f3, %f2;
    mov.b32 %r40, %f3;
    shfl.sync.bfly.b32 %r41, %r40, 1, 0x1f, 0xffffffff;
    mov.b32 %f2, %r41;
    add.f32 %f3, %f3, %f2;
    setp.eq.u32 %p5, %r8, 0;
    @%p5 st.shared.f32 [%r14], %f3;
PQ8_W:
    bar.sync 0;
    mov.u32 %r16, red;
    ld.shared.f32 %f4, [%r16];
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f6, %f4, %f5;
    ld.param.f32 %f7, [eps];
    add.f32 %f6, %f6, %f7;
    rsqrt.approx.f32 %f6, %f6;
    mov.u32 %r17, %r5;
PQ8_N:
    setp.ge.u32 %p6, %r17, %r0;
    @%p6 bra PQ8_ND;
    mul.wide.u32 %rd9, %r17, 4;
    add.s64 %rd10, %rd2, %rd9;
    add.s64 %rd11, %rd3, %rd9;
    ld.global.f32 %f8, [%rd10];
    ld.global.f32 %f9, [%rd11];
    mul.f32 %f8, %f8, %f6;
    mul.f32 %f8, %f8, %f9;
    mov.u32 %r19, sh;
    mad.lo.u32 %r18, %r17, 4, %r19;
    st.shared.f32 [%r18], %f8;
    add.u32 %r17, %r17, 256;
    bra PQ8_N;
PQ8_ND:
    bar.sync 0;
    shr.u32 %r20, %r1, 1;
    mov.u32 %r21, %r5;
PQ8_R:
    setp.ge.u32 %p7, %r21, %r0;
    @%p7 bra PQ8_RD;
    setp.lt.u32 %p8, %r21, %r20;
    @!%p8 bra PQ8_COPY;
    mov.u32 %r22, sh;
    mad.lo.u32 %r23, %r21, 4, %r22;
    ld.shared.f32 %f10, [%r23];
    add.u32 %r24, %r21, %r20;
    mad.lo.u32 %r25, %r24, 4, %r22;
    ld.shared.f32 %f11, [%r25];
    ld.param.u64 %rd14, [rope_ptr];
    mov.u32 %mx4, %r4;
    ld.param.u64 %mxd0, [mpos_ptr];
    setp.eq.u64 %mxp0, %mxd0, 0;
    @%mxp0 bra PQ8R_MPDONE;
    ld.param.u32 %mx1, [s0];
    ld.param.u32 %mx2, [s1];
    add.u32 %mx3, %mx1, %mx2;
    ld.param.u32 %mx5, [s2];
    add.u32 %mx3, %mx3, %mx5;
    mov.u32 %mx0, 0;
    setp.eq.u32 %mxp1, %mx3, 0;
    @%mxp1 bra PQ8R_MPMOD;
    rem.u32 %mx0, %r21, %mx3;
PQ8R_MPMOD:
    rem.u32 %mx6, %mx0, 3;
    setp.eq.u32 %mxp2, %mx6, 0;
    setp.eq.u32 %mxp3, %mx6, 1;
    setp.eq.u32 %mxp4, %mx6, 2;
    mul.lo.u32 %mx5, %mx1, 3;
    setp.lt.u32 %mxp5, %mx0, %mx5;
    and.pred %mxp2, %mxp2, %mxp5;
    ld.param.u32 %mx2, [s1];
    mul.lo.u32 %mx5, %mx2, 3;
    setp.lt.u32 %mxp5, %mx0, %mx5;
    and.pred %mxp3, %mxp3, %mxp5;
    ld.param.u32 %mx6, [s2];
    mul.lo.u32 %mx5, %mx6, 3;
    setp.lt.u32 %mxp5, %mx0, %mx5;
    and.pred %mxp4, %mxp4, %mxp5;
    mov.u32 %mx4, 0;
    @%mxp2 ld.global.u32 %mx4, [%mxd0];
    @%mxp3 ld.global.u32 %mx4, [%mxd0+4];
    @%mxp4 ld.global.u32 %mx4, [%mxd0+8];
PQ8R_MPDONE:
    mul.lo.u32 %r26, %mx4, %r1;
    add.u32 %r26, %r26, %r21;
    mul.wide.u32 %rd15, %r26, 4;
    add.s64 %rd16, %rd14, %rd15;
    ld.global.f32 %f12, [%rd16];
    add.u32 %r28, %r26, %r20;
    mul.wide.u32 %rd17, %r28, 4;
    add.s64 %rd18, %rd14, %rd17;
    ld.global.f32 %f13, [%rd18];
    mul.f32 %f14, %f10, %f12;
    mul.f32 %f15, %f11, %f13;
    sub.f32 %f14, %f14, %f15;
    mul.f32 %f15, %f10, %f13;
    mul.f32 %f16, %f11, %f12;
    add.f32 %f15, %f15, %f16;
    @%p12 bra PQ8_RK;
    mul.wide.u32 %rd19, %r21, 4;
    add.s64 %rd20, %rd4, %rd19;
    st.global.f32 [%rd20], %f14;
    mul.wide.u32 %rd21, %r24, 4;
    add.s64 %rd22, %rd4, %rd21;
    st.global.f32 [%rd22], %f15;
    bra PQ8_NEXT;
PQ8_RK:
    mov.u32 %r22, sh;
    mad.lo.u32 %r23, %r21, 4, %r22;
    st.shared.f32 [%r23], %f14;
    mad.lo.u32 %r23, %r24, 4, %r22;
    st.shared.f32 [%r23], %f15;
    bra PQ8_NEXT;
PQ8_COPY:
    setp.lt.u32 %p9, %r21, %r1;
    @%p9 bra PQ8_NEXT;
    mov.u32 %r22, sh;
    mad.lo.u32 %r23, %r21, 4, %r22;
    ld.shared.f32 %f10, [%r23];
    @%p12 bra PQ8_NEXT;
    mul.wide.u32 %rd19, %r21, 4;
    add.s64 %rd20, %rd4, %rd19;
    st.global.f32 [%rd20], %f10;
PQ8_NEXT:
    add.u32 %r21, %r21, 256;
    bra PQ8_R;
PQ8_RD:
    bar.sync 0;
    @!%p12 bra PQ8_END;
    @%p15 bra PQ8_K6;

    // ---- K: absmax over the row, quantize to int8 ----
    mov.f32 %f20, 0f00000000;
    mov.u32 %r21, %r5;
PQ8_MAX:
    setp.ge.u32 %p7, %r21, %r0;
    @%p7 bra PQ8_MAXD;
    mov.u32 %r22, sh;
    mad.lo.u32 %r23, %r21, 4, %r22;
    ld.shared.f32 %f21, [%r23];
    abs.f32 %f21, %f21;
    max.f32 %f20, %f20, %f21;
    add.u32 %r21, %r21, 256;
    bra PQ8_MAX;
PQ8_MAXD:
""" + _BF_MAX5 + r"""
    setp.eq.u32 %p2, %r8, 0;
    mov.u32 %r14, red;
    mad.lo.u32 %r15, %r7, 4, %r14;
    @%p2 st.shared.f32 [%r15], %f20;
    bar.sync 0;
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra PQ8_KSCALE;
    mov.f32 %f20, 0f00000000;
    mad.lo.u32 %r15, %r8, 4, %r14;
    setp.lt.u32 %p4, %r8, 8;
    @%p4 ld.shared.f32 %f20, [%r15];
""" + _BF_MAX5 + r"""
    setp.eq.u32 %p5, %r8, 0;
    @%p5 st.shared.f32 [%r14], %f20;
PQ8_KSCALE:
    bar.sync 0;
    ld.shared.f32 %f22, [%r14];
    setp.eq.f32 %p6, %f22, 0f00000000;
    mov.f32 %f24, 0f00000000;
    div.rn.f32 %f24, 0f42FE0000, %f22;
    @%p6 mov.f32 %f24, 0f00000000;
    mov.f32 %f26, 0f3F800000;
    setp.eq.f32 %p11, %f24, 0f00000000;
    div.rn.f32 %f26, 0f3F800000, %f24;
    @%p11 mov.f32 %f26, 0f3F800000;
    mul.lo.u32 %r12, %r4, %r3;
    add.u32 %r12, %r12, %r10;
    mul.wide.u32 %rd10, %r12, 4;
    ld.param.u64 %rd11, [ks_ptr];
    add.s64 %rd12, %rd11, %rd10;
    setp.eq.u32 %p13, %r5, 0;
    @%p13 st.global.f32 [%rd12], %f26;
    mov.u32 %r21, %r5;
PQ8_QK:
    setp.ge.u32 %p7, %r21, %r0;
    @%p7 bra PQ8_QKD;
    mov.u32 %r22, sh;
    mad.lo.u32 %r23, %r21, 4, %r22;
    ld.shared.f32 %f27, [%r23];
    mul.f32 %f27, %f27, %f24;
    cvt.rni.s32.f32 %s1, %f27;
    max.s32 %s1, %s1, -127;
    min.s32 %s1, %s1, 127;
    and.b32 %r24, %s1, 255;
    mul.wide.u32 %rd14, %r21, 1;
    add.s64 %rd13, %rd4, %rd14;
    st.global.u8 [%rd13], %r24;
    add.u32 %r21, %r21, 256;
    bra PQ8_QK;
PQ8_QKD:
    bar.sync 0;

    // ---- V ----
PQ8_VDISP:
    setp.eq.u32 %p16, %r30, 3;           // V is q6 (K write may clobber p16)
    ld.param.u64 %rd15, [v_ptr];
    mul.lo.u32 %r11, %r10, %r0;          // kvh*hd
    mul.wide.u32 %rd16, %r11, 4;
    add.s64 %rd17, %rd15, %rd16;         // this kv head's v row
    mul.lo.u32 %r12, %r4, %r3;           // t*nkv
    add.u32 %r12, %r12, %r10;            // t*nkv + kvh
    @%p16 bra PQ8_VQ6;
    @%p14 bra PQ8_VQ4B;

    // ---- q8 V: one scale per row, folded into the softmax weights ----
    mov.f32 %f20, 0f00000000;
    mov.u32 %r21, %r5;
PQ8_VMAX:
    setp.ge.u32 %p7, %r21, %r0;
    @%p7 bra PQ8_VMAXD;
    mul.wide.u32 %rd18, %r21, 4;
    add.s64 %rd19, %rd17, %rd18;
    ld.global.f32 %f21, [%rd19];
    abs.f32 %f21, %f21;
    max.f32 %f20, %f20, %f21;
    add.u32 %r21, %r21, 256;
    bra PQ8_VMAX;
PQ8_VMAXD:
""" + _BF_MAX5 + r"""
    setp.eq.u32 %p2, %r8, 0;
    mov.u32 %r14, red;
    mad.lo.u32 %r15, %r7, 4, %r14;
    @%p2 st.shared.f32 [%r15], %f20;
    bar.sync 0;
    setp.ne.u32 %p3, %r7, 0;
    @%p3 bra PQ8_VSCALE;
    mov.f32 %f20, 0f00000000;
    mad.lo.u32 %r15, %r8, 4, %r14;
    setp.lt.u32 %p4, %r8, 8;
    @%p4 ld.shared.f32 %f20, [%r15];
""" + _BF_MAX5 + r"""
    setp.eq.u32 %p5, %r8, 0;
    @%p5 st.shared.f32 [%r14], %f20;
PQ8_VSCALE:
    bar.sync 0;
    ld.shared.f32 %f22, [%r14];
    setp.eq.f32 %p6, %f22, 0f00000000;
    div.rn.f32 %f24, 0f42FE0000, %f22;   // 127/absmax
    @%p6 mov.f32 %f24, 0f00000000;
    mov.f32 %f26, 0f3F800000;
    setp.eq.f32 %p11, %f24, 0f00000000;
    div.rn.f32 %f26, 0f3F800000, %f24;
    @%p11 mov.f32 %f26, 0f3F800000;
    mul.wide.u32 %rd10, %r12, 4;
    ld.param.u64 %rd11, [vs_ptr];
    add.s64 %rd12, %rd11, %rd10;
    setp.eq.u32 %p13, %r5, 0;
    @%p13 st.global.f32 [%rd12], %f26;
    mul.lo.u32 %r13, %r12, %r0;
    mul.wide.u32 %rd20, %r13, 1;
    ld.param.u64 %rd21, [vc_ptr];
    add.s64 %rd22, %rd21, %rd20;
    mov.u32 %r21, %r5;
PQ8_VQ8:
    setp.ge.u32 %p7, %r21, %r0;
    @%p7 bra PQ8_END;
    mul.wide.u32 %rd18, %r21, 4;
    add.s64 %rd19, %rd17, %rd18;
    ld.global.f32 %f27, [%rd19];
    mul.f32 %f27, %f27, %f24;
    cvt.rni.s32.f32 %s1, %f27;
    max.s32 %s1, %s1, -127;
    min.s32 %s1, %s1, 127;
    and.b32 %r24, %s1, 255;
    mul.wide.u32 %rd18, %r21, 1;
    add.s64 %rd23, %rd22, %rd18;
    st.global.u8 [%rd23], %r24;
    add.u32 %r21, %r21, 256;
    bra PQ8_VQ8;

    // ---- q4 V: one f32 scale per 32 values (llama.cpp-style blocks) ----
    // Block b covers values [32b, 32b+32) of the row, so one warp == one block
    // on hd=256. d = absmax/7 is stored; the decode kernel multiplies by it.
PQ8_VQ4B:
    shl.b32 %r40, %r7, 5;                // 32*warp
    setp.ge.u32 %p17, %r40, %r0;         // hd < 256: extra warps sit idle
    mov.f32 %f30, 0f00000000;
    @%p17 bra PQ8_VBDONE;
    add.u32 %r41, %r40, %r8;
    mul.wide.u32 %rd18, %r41, 4;
    add.s64 %rd19, %rd17, %rd18;
    ld.global.f32 %f30, [%rd19];
PQ8_VBDONE:
    abs.f32 %f30, %f30;
    mov.b32 %r40, %f30;
    shfl.sync.bfly.b32 %r41, %r40, 16, 0x1f, 0xffffffff;
    mov.b32 %f34, %r41;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r40, %f30;
    shfl.sync.bfly.b32 %r41, %r40, 8, 0x1f, 0xffffffff;
    mov.b32 %f34, %r41;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r40, %f30;
    shfl.sync.bfly.b32 %r41, %r40, 4, 0x1f, 0xffffffff;
    mov.b32 %f34, %r41;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r40, %f30;
    shfl.sync.bfly.b32 %r41, %r40, 2, 0x1f, 0xffffffff;
    mov.b32 %f34, %r41;
    max.f32 %f30, %f30, %f34;
    mov.b32 %r40, %f30;
    shfl.sync.bfly.b32 %r41, %r40, 1, 0x1f, 0xffffffff;
    mov.b32 %f34, %r41;
    max.f32 %f30, %f30, %f34;
    shr.u32 %r44, %r0, 5;                // nb = hd/32
    mad.lo.u32 %r45, %r12, %r44, %r7;    // (t*nkv+kvh)*nb + warp
    mul.wide.u32 %rd40, %r45, 4;
    ld.param.u64 %rd41, [vs_ptr];
    add.s64 %rd42, %rd41, %rd40;
    div.rn.f32 %f31, %f30, 0f40E00000;   // d = absmax/7
    setp.eq.u32 %p16, %r8, 0;
    setp.lt.u32 %p18, %r7, %r44;
    and.pred %p16, %p16, %p18;
    @%p16 st.global.f32 [%rd42], %f31;
    bar.sync 0;                          // scales are read back below
    mul.lo.u32 %r13, %r12, %r0;
    shr.u32 %r13, %r13, 1;               // bytes per row
    mul.wide.u32 %rd20, %r13, 1;
    ld.param.u64 %rd21, [vc_ptr];
    add.s64 %rd22, %rd21, %rd20;
    shr.u32 %r25, %r0, 1;
    mul.lo.u32 %r46, %r12, %r44;
    mov.u32 %r21, %r5;
PQ8_VQ4L:
    setp.ge.u32 %p7, %r21, %r25;
    @%p7 bra PQ8_END;
    shr.u32 %r45, %r21, 4;               // block of this byte
    add.u32 %r45, %r45, %r46;
    mul.wide.u32 %rd40, %r45, 4;
    ld.param.u64 %rd41, [vs_ptr];
    add.s64 %rd42, %rd41, %rd40;
    ld.global.f32 %f29, [%rd42];
    mov.f32 %f33, 0f3F800000;
    setp.eq.f32 %p17, %f29, 0f00000000;
    div.rn.f32 %f33, 0f3F800000, %f29;
    @%p17 mov.f32 %f33, 0f3F800000;
    shl.b32 %r26, %r21, 1;
    mul.wide.u32 %rd18, %r26, 4;
    add.s64 %rd19, %rd17, %rd18;
    ld.global.f32 %f27, [%rd19];
    add.u32 %r27, %r26, 1;
    mul.wide.u32 %rd24, %r27, 4;
    add.s64 %rd25, %rd17, %rd24;
    ld.global.f32 %f28, [%rd25];
    mul.f32 %f27, %f27, %f33;
    mul.f32 %f28, %f28, %f33;
    cvt.rni.s32.f32 %s1, %f27;
    max.s32 %s1, %s1, -7;
    min.s32 %s1, %s1, 7;
    add.s32 %s1, %s1, 8;
    cvt.rni.s32.f32 %s2, %f28;
    max.s32 %s2, %s2, -7;
    min.s32 %s2, %s2, 7;
    add.s32 %s2, %s2, 8;
    shl.b32 %s2, %s2, 4;
    or.b32 %r24, %s1, %s2;
    mul.wide.u32 %rd18, %r21, 1;
    add.s64 %rd23, %rd22, %rd18;
    st.global.u8 [%rd23], %r24;
    add.u32 %r21, %r21, 256;
    bra PQ8_VQ4L;
    // ---- q6 K: 6 bits, one f32 scale per 32 values ------------------------
    // Layout per (pos, kv head), 3*hd/4 bytes:
    //   [0, hd/2)          low nibbles, value i at byte i/2 (low/high nibble)
    //   [hd/2, 3*hd/4)     high 2 bits, value i at byte hd/2 + i/4, bits 2*(i%4)
    // u = lo | hi<<4 in [0,63] stores the signed value u-32.
PQ8_K6:
    shr.u32 %r44, %r0, 5;                // nb = hd/32
    mul.lo.u32 %r45, %r4, %r3;           // t*nkv
    add.u32 %r45, %r45, %r10;            // + kvh
    mul.lo.u32 %r46, %r0, 3;
    shr.u32 %r46, %r46, 2;               // rowbytes = 3*hd/4
    mul.lo.u32 %r47, %r45, %r46;         // row base
    mad.lo.u32 %r48, %r45, %r44, %r7;    // scale index (t*nkv+kvh)*nb + block
    shl.b32 %r49, %r7, 5;
    add.u32 %r49, %r49, %r8;             // i = 32*block + lane

    // K: rope output is staged in shared
    mov.u32 %r50, sh;
    mad.lo.u32 %r51, %r49, 4, %r50;
    ld.shared.f32 %f29, [%r51];
""" + _q6_write("ks_ptr", "PQ6K", "kc_ptr", _Q6_SCALE_HINT, _Q6_PACK_HINT) + r"""
    bra PQ8_VDISP;

    // ---- q6 V: same layout, independent of the K format ------------------
PQ8_VQ6:
    shr.u32 %r44, %r0, 5;                // nb = hd/32
    mul.lo.u32 %r45, %r4, %r3;           // t*nkv
    add.u32 %r45, %r45, %r10;            // + kvh
    mul.lo.u32 %r46, %r0, 3;
    shr.u32 %r46, %r46, 2;               // rowbytes = 3*hd/4
    mul.lo.u32 %r47, %r45, %r46;         // row base
    mad.lo.u32 %r48, %r45, %r44, %r7;    // scale index (t*nkv+kvh)*nb + block
    shl.b32 %r49, %r7, 5;
    add.u32 %r49, %r49, %r8;             // i = 32*block + lane
    ld.param.u64 %rd15, [v_ptr];
    mul.lo.u32 %r11, %r10, %r0;
    mul.wide.u32 %rd16, %r11, 4;
    add.s64 %rd17, %rd15, %rd16;
    mul.wide.u32 %rd18, %r49, 4;
    add.s64 %rd19, %rd17, %rd18;
    ld.global.f32 %f29, [%rd19];
""" + _q6_write("vs_ptr", "PQ6V", "vc_ptr", "", "") + r"""
    bra PQ8_END;

PQ8_END:
    ret;
}

.visible .entry attn_decode_q8(
    .param .u64 q_ptr,
    .param .u64 kc_ptr,
    .param .u64 ks_ptr,
    .param .u64 vc_ptr,
    .param .u64 vs_ptr,
    .param .u64 out_ptr,
    .param .u64 sc_ptr,
    .param .u64 pos_ptr,
    .param .u32 pos0,
    .param .u32 qstride,
    .param .u32 scstride,
    .param .u32 ostride,
    .param .u32 hd,
    .param .u32 nkv,
    .param .u32 rep,
    .param .u32 nhead,
    .param .u32 smax,
    .param .u32 vtype,
    .param .u32 ktype,
    .param .f32 scale,
    .param .u32 gate_type
)
{
    .reg .u32 %r<64>;
    .reg .u64 %rd<64>;
    .reg .f32 %f<48>;
    .reg .s32 %s<8>;
    .reg .pred %p<24>;
    .reg .u32 %gt;
    .reg .pred %psw;
    ld.param.u32 %gt, [gate_type];
    setp.eq.u32 %psw, %gt, 1;
    ld.param.u32 %r0, [hd];
    ld.param.u32 %r1, [nkv];
    ld.param.u32 %r2, [rep];
    ld.param.u32 %r3, [nhead];
    ld.param.u32 %r30, [vtype];
    ld.param.u32 %r31, [ktype];
    // pos0 == -1 means "read the scalar position from pos_ptr" (graph decode);
    // otherwise it is the base position of a batched prefill launch and the
    // token index comes from ctaid.y.
    ld.param.u32 %r4, [pos0];
    mov.u32 %r55, %ctaid.y;
    setp.eq.u32 %p20, %r4, 0xffffffff;
    @!%p20 bra DQ8_POS;
    ld.param.u64 %rd32, [pos_ptr];
    ld.global.u32 %r4, [%rd32];
DQ8_POS:
    add.u32 %r4, %r4, %r55;
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %ctaid.x;
    shr.u32 %r8, %r5, 5;
    and.b32 %r9, %r5, 31;
    mul.lo.u32 %r10, %r6, 8;
    add.u32 %r10, %r10, %r8;
    setp.lt.u32 %p0, %r10, %r3;
    @%p0 bra DQ8_H;
    sub.u32 %r10, %r3, 1;
DQ8_H:
    div.u32 %r11, %r10, %r2;
    setp.ge.u32 %p14, %r30, 2;
    setp.eq.u32 %p15, %r31, 3;           // K is q6
    setp.eq.u32 %p16, %r30, 3;           // V is q6
    ld.param.u64 %rd0, [q_ptr];
    ld.param.u32 %r56, [qstride];
    mul.wide.u32 %rd50, %r55, %r56;
    add.s64 %rd0, %rd0, %rd50;
    mul.lo.u32 %r12, %r10, %r0;
    add.u32 %r12, %r12, %r12;
    mul.wide.u32 %rd1, %r12, 4;
    add.s64 %rd2, %rd0, %rd1;
    ld.param.u32 %r14, [smax];
    mul.lo.u32 %r15, %r10, %r14;   // per-head score row
    mul.lo.u32 %r15, %r15, 4;
    ld.param.u64 %rd22, [sc_ptr];
    ld.param.u32 %r57, [scstride];
    mul.wide.u32 %rd51, %r55, %r57;
    add.s64 %rd22, %rd22, %rd51;
    ld.param.u32 %r58, [ostride];
    mul.wide.u32 %rd52, %r55, %r58;
    mul.wide.u32 %rd24, %r15, 1;
    add.s64 %rd25, %rd22, %rd24;
    mul.lo.u32 %r16, %r1, %r0;
    mul.lo.u32 %r17, %r11, %r0;
    mov.u32 %r33, %r16;
    mov.u32 %r34, %r17;
    @!%p14 bra DQ8_VSTR;
    shr.u32 %r33, %r33, 1;
    shr.u32 %r34, %r34, 1;
DQ8_VSTR:
    mul.wide.u32 %rd3, %r17, 1;
    ld.param.u64 %rd4, [kc_ptr];
    add.s64 %rd5, %rd4, %rd3;
    mul.wide.u32 %rd6, %r34, 1;
    ld.param.u64 %rd7, [vc_ptr];
    add.s64 %rd8, %rd7, %rd6;
    ld.param.u64 %rd27, [ks_ptr];
    mov.b64 %rd28, %rd27;
    ld.param.u64 %rd29, [vs_ptr];
    mov.b64 %rd30, %rd29;
    shr.u32 %r50, %r0, 5;
    mul.lo.u32 %r50, %r1, %r50;
    mul.lo.u32 %r51, %r11, %r0;
    shr.u32 %r51, %r51, 5;
    ld.param.f32 %f20, [scale];
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r18, 0;
DQ8_L:
    setp.gt.u32 %p1, %r18, %r4;
    @%p1 bra DQ8_D;
    mul.wide.u32 %rd40, %r18, %r16;
    add.s64 %rd9, %rd5, %rd40;
    mov.f32 %f0, 0f00000000;
    @%p15 bra DQ8_K6SCAN;
    mov.u32 %r20, %r9;
DQ8_K:
    setp.ge.u32 %p2, %r20, %r0;
    @%p2 bra DQ8_KD;
    mul.wide.u32 %rd10, %r20, 1;
    add.s64 %rd11, %rd9, %rd10;
    ld.global.s8 %s1, [%rd11];
    cvt.rn.f32.s32 %f3, %s1;
    mul.wide.u32 %rd12, %r20, 4;
    add.s64 %rd13, %rd2, %rd12;
    ld.global.f32 %f2, [%rd13];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r20, %r20, 32;
    bra DQ8_K;
DQ8_K6SCAN:
    mov.u32 %r20, %r9;                   // lane
    shr.u32 %r56, %r0, 1;
    shr.u32 %r57, %r0, 2;
    add.u32 %r56, %r56, %r57;            // rowbytes
    mul.lo.u32 %r57, %r1, %r56;          // nkv*rowbytes
    mul.lo.u32 %r58, %r18, %r57;         // t*nkv*rowbytes
    mul.lo.u32 %r59, %r11, %r56;         // kvh*rowbytes
    add.u32 %r58, %r58, %r59;            // row base
    mov.u32 %r55, 0;                     // 64-value base
DQ8_K6L:
    setp.ge.u32 %p2, %r55, %r0;
    @%p2 bra DQ8_KD;
    // low byte holds the two low nibbles of values (64j+2l, +1)
    shr.u32 %r59, %r55, 6;               // j
    shl.b32 %r59, %r59, 5;               // 32j
    add.u32 %r59, %r59, %r20;            // 32j + l
    add.u32 %r59, %r59, %r58;
    mul.wide.u32 %rd10, %r59, 1;
    add.s64 %rd11, %rd4, %rd10;
    ld.global.u8 %r61, [%rd11];
    // high byte holds the high bits of four consecutive values
    shr.u32 %r59, %r0, 1;
    add.u32 %r59, %r59, %r58;            // hd/2 + row base
    shr.u32 %r60, %r55, 6;               // j
    shl.b32 %r60, %r60, 4;               // 16j
    add.u32 %r59, %r59, %r60;
    shr.u32 %r60, %r20, 1;               // l/2
    add.u32 %r59, %r59, %r60;
    mul.wide.u32 %rd10, %r59, 1;
    add.s64 %rd11, %rd4, %rd10;
    ld.global.u8 %r62, [%rd11];
    and.b32 %r63, %r61, 15;
    shr.u32 %r61, %r61, 4;
    and.b32 %r61, %r61, 15;
    and.b32 %r59, %r20, 1;
    shl.b32 %r59, %r59, 2;               // (l&1)*4
    shr.u32 %r62, %r62, %r59;
    and.b32 %r60, %r62, 3;
    shr.u32 %r62, %r62, 2;
    and.b32 %r62, %r62, 3;
    shl.b32 %r60, %r60, 4;
    or.b32 %r63, %r63, %r60;             // u0
    shl.b32 %r62, %r62, 4;
    or.b32 %r61, %r61, %r62;             // u1
    add.s32 %s1, %r63, -32;
    add.s32 %s2, %r61, -32;
    cvt.rn.f32.s32 %f3, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    shr.u32 %r59, %r55, 6;
    shl.b32 %r59, %r59, 5;
    add.u32 %r59, %r59, %r20;
    shl.b32 %r59, %r59, 1;               // 2l + 64j
    mul.wide.u32 %rd10, %r59, 4;
    add.s64 %rd11, %rd2, %rd10;
    ld.global.v2.f32 {%f2, %f5}, [%rd11];
    shr.u32 %r60, %r55, 5;               // 2j
    shr.u32 %r63, %r20, 4;               // l/16
    add.u32 %r60, %r60, %r63;            // block
    mad.lo.u32 %r63, %r18, %r50, %r51;
    add.u32 %r63, %r63, %r60;
    mul.wide.u32 %rd10, %r63, 4;
    add.s64 %rd11, %rd28, %rd10;
    ld.global.f32 %f4, [%rd11];
    mul.f32 %f2, %f2, %f4;
    mul.f32 %f5, %f5, %f4;
    fma.rn.f32 %f0, %f2, %f3, %f0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    add.u32 %r55, %r55, 64;
    bra DQ8_K6L;
DQ8_KD:
""" + _BF_SUM5 + r"""
    @%p15 bra DQ8_KSCD;
    mul.lo.u32 %r22, %r18, %r1;
    add.u32 %r22, %r22, %r11;
    mul.wide.u32 %rd14, %r22, 4;
    add.s64 %rd15, %rd28, %rd14;
    ld.global.f32 %f4, [%rd15];
    mul.f32 %f0, %f0, %f4;
DQ8_KSCD:
    mul.f32 %f0, %f0, %f20;
    setp.eq.u32 %p3, %r9, 0;
    mul.wide.u32 %rd16, %r18, 4;
    add.s64 %rd17, %rd25, %rd16;
    @%p3 st.global.f32 [%rd17], %f0;
    @%p3 max.f32 %f1, %f1, %f0;
    add.u32 %r18, %r18, 1;
    bra DQ8_L;
DQ8_D:
    // Softmax is spread over the warp: each lane owns t = lane, lane+32, ...
    // The old code ran the exp and normalisation loops on lane 0 only while
    // 31 lanes idled, which is O(len) of the critical path.
    shfl.sync.idx.b32 %f4, %f1, 0, 0x1f, 0xffffffff;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r22, %r9;
DQ8_EXP:
    setp.gt.u32 %p5, %r22, %r4;
    @%p5 bra DQ8_EXPD;
    mul.wide.u32 %rd28, %r22, 4;
    add.s64 %rd29, %rd25, %rd28;
    ld.global.f32 %f6, [%rd29];
    sub.f32 %f6, %f6, %f4;
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f6, %f6;
    st.global.f32 [%rd29], %f6;
    add.f32 %f5, %f5, %f6;
    add.u32 %r22, %r22, 32;
    bra DQ8_EXP;
DQ8_EXPD:
    mov.b32 %r22, %f5;
    shfl.sync.bfly.b32 %r23, %r22, 16, 0x1f, 0xffffffff;
    mov.b32 %f6, %r23;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r22, %f5;
    shfl.sync.bfly.b32 %r23, %r22, 8, 0x1f, 0xffffffff;
    mov.b32 %f6, %r23;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r22, %f5;
    shfl.sync.bfly.b32 %r23, %r22, 4, 0x1f, 0xffffffff;
    mov.b32 %f6, %r23;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r22, %f5;
    shfl.sync.bfly.b32 %r23, %r22, 2, 0x1f, 0xffffffff;
    mov.b32 %f6, %r23;
    add.f32 %f5, %f5, %f6;
    mov.b32 %r22, %f5;
    shfl.sync.bfly.b32 %r23, %r22, 1, 0x1f, 0xffffffff;
    mov.b32 %f6, %r23;
    add.f32 %f5, %f5, %f6;
    div.rn.f32 %f7, 0f3F800000, %f5;
    mov.u32 %r25, %r9;
DQ8_NORM:
    setp.gt.u32 %p5, %r25, %r4;
    @%p5 bra DQ8_NORMD;
    mul.wide.u32 %rd18, %r25, 4;
    add.s64 %rd19, %rd25, %rd18;
    ld.global.f32 %f11, [%rd19];
    mul.f32 %f11, %f11, %f7;
    @%p14 bra DQ8_NORMW;
    mul.lo.u32 %r26, %r25, %r1;
    add.u32 %r26, %r26, %r11;
    mul.wide.u32 %rd20, %r26, 4;
    add.s64 %rd21, %rd30, %rd20;
    ld.global.f32 %f12, [%rd21];
    mul.f32 %f11, %f11, %f12;
DQ8_NORMW:
    st.global.f32 [%rd19], %f11;
    add.u32 %r25, %r25, 32;
    bra DQ8_NORM;
DQ8_NORMD:
    bar.sync 0;
    // Fast path: q8 V and head_dim % 4 == 0. One u32 load yields four int8
    // weights and four output columns share a single score read. q4 and
    // non-multiple-of-4 head dims keep the scalar loop below.
    and.b32 %r7, %r0, 3;
    setp.eq.u32 %p13, %r7, 0;
    @%p16 bra DQ8_V6FAST;
    @%p14 bra DQ8_VSC;
    @!%p13 bra DQ8_VSC;
    shl.b32 %r24, %r9, 2;
DQ8_VV1:
    setp.ge.u32 %p6, %r24, %r0;
    @%p6 bra DQ8_V1D;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f18, 0f00000000;
    mov.u32 %r25, 0;
DQ8_VV2:
    setp.gt.u32 %p7, %r25, %r4;
    @%p7 bra DQ8_VV2D;
    mul.wide.u32 %rd18, %r25, 4;
    add.s64 %rd19, %rd25, %rd18;
    ld.global.f32 %f11, [%rd19];
    mul.wide.u32 %rd22, %r25, %r33;
    add.s64 %rd23, %rd8, %rd22;
    mul.wide.u32 %rd53, %r24, 1;
    add.s64 %rd54, %rd23, %rd53;
    ld.global.u32 %r59, [%rd54];
    and.b32 %r60, %r59, 0xff;
    shl.b32 %r60, %r60, 24;
    shr.s32 %s1, %r60, 24;
    cvt.rn.f32.s32 %f3, %s1;
    shr.u32 %r61, %r59, 8;
    and.b32 %r61, %r61, 0xff;
    shl.b32 %r61, %r61, 24;
    shr.s32 %s2, %r61, 24;
    cvt.rn.f32.s32 %f6, %s2;
    shr.u32 %r62, %r59, 16;
    and.b32 %r62, %r62, 0xff;
    shl.b32 %r62, %r62, 24;
    shr.s32 %s3, %r62, 24;
    cvt.rn.f32.s32 %f19, %s3;
    shr.u32 %r63, %r59, 24;
    shl.b32 %r63, %r63, 24;
    shr.s32 %s4, %r63, 24;
    cvt.rn.f32.s32 %f20, %s4;
    fma.rn.f32 %f10, %f11, %f3, %f10;
    fma.rn.f32 %f15, %f11, %f6, %f15;
    fma.rn.f32 %f17, %f11, %f19, %f17;
    fma.rn.f32 %f18, %f11, %f20, %f18;
    add.u32 %r25, %r25, 1;
    bra DQ8_VV2;
DQ8_VV2D:
""" + _attn_v4_tail("DQ8_VV1") + r"""
DQ8_VSC:
    mov.u32 %r24, %r9;
DQ8_V1:
    setp.ge.u32 %p6, %r24, %r0;
    @%p6 bra DQ8_V1D;
    mov.f32 %f10, 0f00000000;
    mov.u32 %r25, 0;
DQ8_V2:
    setp.gt.u32 %p7, %r25, %r4;
    @%p7 bra DQ8_V2D;
    mul.wide.u32 %rd18, %r25, 4;
    add.s64 %rd19, %rd25, %rd18;
    ld.global.f32 %f11, [%rd19];
    mul.wide.u32 %rd22, %r25, %r33;
    add.s64 %rd23, %rd8, %rd22;
    @%p16 bra DQ8_V2Q6;
    @%p14 bra DQ8_V2Q4;
    mul.wide.u32 %rd40, %r24, 1;
    add.s64 %rd41, %rd23, %rd40;
    ld.global.s8 %s1, [%rd41];
    cvt.rn.f32.s32 %f13, %s1;
    bra DQ8_V2A;
DQ8_V2Q4:
    shr.u32 %r27, %r24, 1;
    mul.wide.u32 %rd40, %r27, 1;
    add.s64 %rd41, %rd23, %rd40;
    ld.global.u8 %r28, [%rd41];
    and.b32 %r29, %r24, 1;
    shl.b32 %r29, %r29, 2;
    shr.u32 %r28, %r28, %r29;
    and.b32 %r28, %r28, 15;
    sub.s32 %s2, %r28, 8;
    cvt.rn.f32.s32 %f13, %s2;
    mul.lo.u32 %r43, %r25, %r50;
    add.u32 %r43, %r43, %r51;
    shr.u32 %r44, %r24, 5;
    add.u32 %r43, %r43, %r44;
    mul.wide.u32 %rd44, %r43, 4;
    add.s64 %rd44, %rd44, %rd30;
    ld.global.f32 %f16, [%rd44];
    mul.f32 %f13, %f13, %f16;
    bra DQ8_V2A;
DQ8_V2Q6:
    // q6 V: 6-bit value at output column r24, per-32 block scale
    shr.u32 %r59, %r0, 1;
    shr.u32 %r60, %r0, 2;
    add.u32 %r59, %r59, %r60;            // rowbytes
    mul.lo.u32 %r60, %r1, %r59;
    mul.lo.u32 %r61, %r25, %r60;         // t*
    mul.lo.u32 %r60, %r11, %r59;
    add.u32 %r61, %r61, %r60;            // row base
    shr.u32 %r60, %r24, 1;
    add.u32 %r60, %r60, %r61;
    mul.wide.u32 %rd40, %r60, 1;
    add.s64 %rd41, %rd7, %rd40;
    ld.global.u8 %r63, [%rd41];
    shr.u32 %r60, %r0, 1;
    shr.u32 %r59, %r24, 2;
    add.u32 %r59, %r59, %r60;
    add.u32 %r59, %r59, %r61;
    mul.wide.u32 %rd40, %r59, 1;
    add.s64 %rd41, %rd7, %rd40;
    ld.global.u8 %r60, [%rd41];
    and.b32 %r59, %r24, 1;
    shl.b32 %r59, %r59, 2;
    shr.u32 %r63, %r63, %r59;
    and.b32 %r63, %r63, 15;
    and.b32 %r59, %r24, 3;
    shl.b32 %r59, %r59, 1;
    shr.u32 %r60, %r60, %r59;
    and.b32 %r60, %r60, 3;
    shl.b32 %r60, %r60, 4;
    or.b32 %r63, %r63, %r60;
    sub.s32 %s2, %r63, 32;
    cvt.rn.f32.s32 %f13, %s2;
    shr.u32 %r62, %r24, 5;
    mad.lo.u32 %r60, %r25, %r50, %r51;
    add.u32 %r60, %r60, %r62;
    mul.wide.u32 %rd40, %r60, 4;
    add.s64 %rd40, %rd40, %rd30;
    ld.global.f32 %f16, [%rd40];
    mul.f32 %f13, %f13, %f16;
    bra DQ8_V2A;
DQ8_V2A:
    fma.rn.f32 %f10, %f11, %f13, %f10;
    add.u32 %r25, %r25, 1;
    bra DQ8_V2;
DQ8_V2D:
    add.u32 %r27, %r24, %r0;
    mul.wide.u32 %rd42, %r27, 4;
    add.s64 %rd43, %rd2, %rd42;
    ld.global.f32 %f13, [%rd43];
    neg.f32 %f14, %f13;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    add.f32 %f14, %f14, 0f3F800000;
    selp.f32 %f15, %f13, 0f3F800000, %psw;
    div.rn.f32 %f15, %f15, %f14;
    mul.f32 %f10, %f10, %f15;
    ld.param.u64 %rd44, [out_ptr];
    add.s64 %rd44, %rd44, %rd52;
    mul.lo.u32 %r28, %r10, %r0;
    add.u32 %r28, %r28, %r24;
    mul.wide.u32 %rd45, %r28, 4;
    add.s64 %rd46, %rd44, %rd45;
    @%p0 st.global.f32 [%rd46], %f10;
    add.u32 %r24, %r24, 32;
    bra DQ8_V1;
// q6 V fast path: four output columns per iteration. Two bytes (a u16 with
// four low nibbles and a u8 with four high pairs) yield four signed values;
// they share one per-32 block scale.
DQ8_V6FAST:
    shl.b32 %r24, %r9, 2;
    shr.u32 %r59, %r0, 1;
    shr.u32 %r60, %r0, 2;
    add.u32 %r59, %r59, %r60;            // rowbytes
    mul.lo.u32 %r60, %r1, %r59;          // nkv*rowbytes
    shr.u32 %r53, %r0, 1;                // hd/2
DQ6_VV1:
    setp.ge.u32 %p6, %r24, %r0;
    @%p6 bra DQ8_V1D;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f18, 0f00000000;
    mov.u32 %r25, 0;
DQ6_VV2:
    setp.gt.u32 %p7, %r25, %r4;
    @%p7 bra DQ6_VV2D;
    mul.wide.u32 %rd18, %r25, 4;
    add.s64 %rd19, %rd25, %rd18;
    ld.global.f32 %f11, [%rd19];
    mul.lo.u32 %r61, %r25, %r60;
    mul.lo.u32 %r62, %r11, %r59;
    add.u32 %r61, %r61, %r62;            // row base
    shr.u32 %r62, %r24, 1;
    add.u32 %r62, %r62, %r61;
    mul.wide.u32 %rd40, %r62, 1;
    add.s64 %rd41, %rd7, %rd40;
    ld.global.u16 %r63, [%rd41];
    add.u32 %r62, %r53, %r61;
    shr.u32 %r54, %r24, 2;
    add.u32 %r62, %r62, %r54;
    mul.wide.u32 %rd40, %r62, 1;
    add.s64 %rd41, %rd7, %rd40;
    ld.global.u8 %r62, [%rd41];
    and.b32 %s1, %r63, 15;
    shr.u32 %r63, %r63, 4;
    and.b32 %s2, %r63, 15;
    shr.u32 %r63, %r63, 4;
    and.b32 %s3, %r63, 15;
    shr.u32 %r63, %r63, 4;
    and.b32 %s4, %r63, 15;
    and.b32 %r63, %r62, 3;
    shl.b32 %r63, %r63, 4;
    or.b32 %s1, %s1, %r63;
    shr.u32 %r62, %r62, 2;
    and.b32 %r63, %r62, 3;
    shl.b32 %r63, %r63, 4;
    or.b32 %s2, %s2, %r63;
    shr.u32 %r62, %r62, 2;
    and.b32 %r63, %r62, 3;
    shl.b32 %r63, %r63, 4;
    or.b32 %s3, %s3, %r63;
    shr.u32 %r62, %r62, 2;
    and.b32 %r63, %r62, 3;
    shl.b32 %r63, %r63, 4;
    or.b32 %s4, %s4, %r63;
    add.s32 %s1, %s1, -32;
    add.s32 %s2, %s2, -32;
    add.s32 %s3, %s3, -32;
    add.s32 %s4, %s4, -32;
    cvt.rn.f32.s32 %f3, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    cvt.rn.f32.s32 %f19, %s3;
    cvt.rn.f32.s32 %f20, %s4;
    shr.u32 %r54, %r24, 5;
    mad.lo.u32 %r62, %r25, %r50, %r51;
    add.u32 %r62, %r62, %r54;
    mul.wide.u32 %rd40, %r62, 4;
    add.s64 %rd40, %rd40, %rd30;
    ld.global.f32 %f16, [%rd40];
    mul.f32 %f3, %f3, %f16;
    mul.f32 %f6, %f6, %f16;
    mul.f32 %f19, %f19, %f16;
    mul.f32 %f20, %f20, %f16;
    fma.rn.f32 %f10, %f11, %f3, %f10;
    fma.rn.f32 %f15, %f11, %f6, %f15;
    fma.rn.f32 %f17, %f11, %f19, %f17;
    fma.rn.f32 %f18, %f11, %f20, %f18;
    add.u32 %r25, %r25, 1;
    bra DQ6_VV2;
DQ6_VV2D:
""" + _attn_v4_tail("DQ6_VV1") + r"""
DQ8_V1D:
    ret;
}

// ---- split-K attention decode over a quantized KV cache ----------------------
// One block per (chunk of keys, group of 8 heads); each warp keeps one head.
// Each block writes a partial (m, l, out) and a tiny merge kernel combines the
// chunks with online softmax. This is what keeps 16k-40k contexts usable: the
// old kernel had a single block per layer serially scanning the whole history.
.visible .entry attn_decode_part_q8(
    .param .u64 q_ptr,
    .param .u64 kc_ptr,
    .param .u64 ks_ptr,
    .param .u64 vc_ptr,
    .param .u64 vs_ptr,
    .param .u64 part_ptr,
    .param .u64 ml_ptr,
    .param .u64 pos_ptr,
    .param .u32 hd,
    .param .u32 nkv,
    .param .u32 rep,
    .param .u32 nhead,
    .param .u32 smax,
    .param .u32 vtype,
    .param .u32 ktype,
    .param .f32 scale,
    .param .u32 chunk,
    .param .u32 gate_type
)
{
    .shared .align 4 .f32 shs[4096];
    .reg .u32 %r<64>;
    .reg .u64 %rd<64>;
    .reg .f32 %f<48>;
    .reg .s32 %s<8>;
    .reg .pred %p<24>;
    .reg .u32 %gt;
    .reg .pred %psw;

    ld.param.u32 %gt, [gate_type];
    setp.eq.u32 %psw, %gt, 1;
    ld.param.u32 %r0, [hd];
    ld.param.u32 %r1, [nkv];
    ld.param.u32 %r2, [rep];
    ld.param.u32 %r3, [nhead];
    ld.param.u32 %r30, [vtype];
    ld.param.u32 %r31, [ktype];
    ld.param.u64 %rd32, [pos_ptr];
    ld.global.u32 %r4, [%rd32];
    ld.param.u32 %r50, [chunk];
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %ctaid.x;               // chunk index
    mov.u32 %r54, %ctaid.y;              // head group
    mul.lo.u32 %r51, %r6, %r50;          // t0 = chunk*chunk
    add.u32 %r52, %r51, %r50;            // t0+chunk
    add.u32 %r53, %r4, 1;
    min.u32 %r52, %r52, %r53;            // t1 = min(t0+chunk, pos+1)
    shl.b32 %r50, %r50, 2;               // warp region stride (bytes)
    shr.u32 %r8, %r5, 5;
    and.b32 %r9, %r5, 31;
    mul.lo.u32 %r10, %r54, 8;
    add.u32 %r10, %r10, %r8;             // head
    setp.lt.u32 %p0, %r10, %r3;
    @%p0 bra DQ8P_H;
    sub.u32 %r10, %r3, 1;
DQ8P_H:
    div.u32 %r11, %r10, %r2;             // kvh
    setp.ge.u32 %p14, %r30, 2;
    setp.eq.u32 %p21, %r31, 3;           // K is q6
    setp.eq.u32 %p22, %r30, 3;           // V is q6
    mov.u32 %r15, shs;
    mad.lo.u32 %r15, %r8, %r50, %r15;    // this warp's score region
    setp.gt.u32 %p15, %r51, %r4;         // t0 > pos: nothing to do
    @%p15 bra DQ8P_EMPTY;
    sub.u32 %r53, %r52, %r51;            // len

    ld.param.u64 %rd0, [q_ptr];
    mul.lo.u32 %r12, %r10, %r0;
    add.u32 %r12, %r12, %r12;
    mul.wide.u32 %rd1, %r12, 4;
    add.s64 %rd2, %rd0, %rd1;
    mul.lo.u32 %r16, %r1, %r0;
    mul.lo.u32 %r17, %r11, %r0;
    mov.u32 %r33, %r16;
    mov.u32 %r34, %r17;
    @!%p14 bra DQ8P_VSTR;
    shr.u32 %r33, %r33, 1;
    shr.u32 %r34, %r34, 1;
DQ8P_VSTR:
    mul.wide.u32 %rd3, %r17, 1;
    ld.param.u64 %rd4, [kc_ptr];
    add.s64 %rd5, %rd4, %rd3;
    mul.wide.u32 %rd6, %r34, 1;
    ld.param.u64 %rd7, [vc_ptr];
    add.s64 %rd8, %rd7, %rd6;
    ld.param.u64 %rd27, [ks_ptr];
    mov.b64 %rd28, %rd27;
    ld.param.u64 %rd29, [vs_ptr];
    mov.b64 %rd30, %rd29;
    ld.param.f32 %f20, [scale];
    shr.u32 %r58, %r0, 5;                // nb = hd/32
    mul.lo.u32 %r59, %r1, %r58;          // nkv*nb
    mul.lo.u32 %r60, %r11, %r0;
    shr.u32 %r60, %r60, 5;               // kvh*nb
    mov.f32 %f1, 0fF149F2CA;             // -1e30
    mov.u32 %r18, %r51;                  // t
DQ8P_L:
    setp.ge.u32 %p1, %r18, %r52;
    @%p1 bra DQ8P_D;
    mul.wide.u32 %rd40, %r18, %r16;
    add.s64 %rd9, %rd5, %rd40;
    mov.f32 %f0, 0f00000000;
    @%p21 bra DQ8P_K6SCAN;
    mov.u32 %r20, %r9;
DQ8P_K:
    setp.ge.u32 %p2, %r20, %r0;
    @%p2 bra DQ8P_KD;
    mul.wide.u32 %rd10, %r20, 1;
    add.s64 %rd11, %rd9, %rd10;
    ld.global.s8 %s1, [%rd11];
    cvt.rn.f32.s32 %f3, %s1;
    mul.wide.u32 %rd12, %r20, 4;
    add.s64 %rd13, %rd2, %rd12;
    ld.global.f32 %f2, [%rd13];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r20, %r20, 32;
    bra DQ8P_K;
DQ8P_K6SCAN:
    mov.u32 %r20, %r9;
    mov.u32 %r55, 0;                     // 64-value base
DQ8P_K6L:
    setp.ge.u32 %p2, %r55, %r0;
    @%p2 bra DQ8P_KD;
    shr.u32 %r56, %r0, 2;
    shr.u32 %r61, %r0, 1;
    add.u32 %r56, %r56, %r61;            // rowbytes
    mul.lo.u32 %r61, %r18, %r1;
    mul.lo.u32 %r61, %r61, %r56;         // t*nkv*rowbytes
    mul.lo.u32 %r62, %r11, %r56;         // kvh*rowbytes
    add.u32 %r61, %r61, %r62;            // row base
    shr.u32 %r62, %r55, 6;
    shl.b32 %r62, %r62, 5;
    add.u32 %r62, %r62, %r20;
    add.u32 %r62, %r62, %r61;
    mul.wide.u32 %rd10, %r62, 1;
    add.s64 %rd11, %rd4, %rd10;
    ld.global.u8 %r63, [%rd11];          // two low nibbles
    shr.u32 %r62, %r0, 1;
    add.u32 %r62, %r62, %r61;
    shr.u32 %r56, %r55, 6;
    shl.b32 %r56, %r56, 4;
    add.u32 %r62, %r62, %r56;
    shr.u32 %r56, %r20, 1;
    add.u32 %r62, %r62, %r56;
    mul.wide.u32 %rd10, %r62, 1;
    add.s64 %rd11, %rd4, %rd10;
    ld.global.u8 %r62, [%rd11];          // four high pairs
    and.b32 %r56, %r63, 15;
    shr.u32 %r63, %r63, 4;
    and.b32 %r63, %r63, 15;
    and.b32 %r61, %r20, 1;
    shl.b32 %r61, %r61, 2;
    shr.u32 %r62, %r62, %r61;
    and.b32 %r61, %r62, 3;
    shl.b32 %r61, %r61, 4;
    or.b32 %r56, %r56, %r61;             // u0
    shr.u32 %r62, %r62, 2;
    and.b32 %r62, %r62, 3;
    shl.b32 %r62, %r62, 4;
    or.b32 %r63, %r63, %r62;             // u1
    add.s32 %s1, %r56, -32;
    add.s32 %s2, %r63, -32;
    cvt.rn.f32.s32 %f3, %s1;
    cvt.rn.f32.s32 %f6, %s2;
    shr.u32 %r56, %r55, 6;
    shl.b32 %r56, %r56, 5;
    add.u32 %r56, %r56, %r20;
    shl.b32 %r56, %r56, 1;
    mul.wide.u32 %rd10, %r56, 4;
    add.s64 %rd11, %rd2, %rd10;
    ld.global.v2.f32 {%f2, %f5}, [%rd11];
    shr.u32 %r56, %r55, 5;
    shr.u32 %r61, %r20, 4;
    add.u32 %r56, %r56, %r61;
    mad.lo.u32 %r61, %r18, %r59, %r60;
    add.u32 %r61, %r61, %r56;
    mul.wide.u32 %rd10, %r61, 4;
    add.s64 %rd11, %rd28, %rd10;
    ld.global.f32 %f4, [%rd11];
    mul.f32 %f2, %f2, %f4;
    mul.f32 %f5, %f5, %f4;
    fma.rn.f32 %f0, %f2, %f3, %f0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    add.u32 %r55, %r55, 64;
    bra DQ8P_K6L;
DQ8P_KD:
""" + _BF_SUM5 + r"""
    @%p21 bra DQ8P_KSCD;
    mul.lo.u32 %r22, %r18, %r1;
    add.u32 %r22, %r22, %r11;
    mul.wide.u32 %rd14, %r22, 4;
    add.s64 %rd15, %rd28, %rd14;
    ld.global.f32 %f4, [%rd15];
    mul.f32 %f0, %f0, %f4;
DQ8P_KSCD:
    mul.f32 %f0, %f0, %f20;
    setp.eq.u32 %p3, %r9, 0;
    sub.u32 %r61, %r18, %r51;
    mad.lo.u32 %r62, %r61, 4, %r15;
    @%p3 st.shared.f32 [%r62], %f0;
    @%p3 max.f32 %f1, %f1, %f0;
    add.u32 %r18, %r18, 1;
    bra DQ8P_L;
DQ8P_D:
    shfl.sync.idx.b32 %f4, %f1, 0, 0x1f, 0xffffffff;
    setp.eq.u32 %p4, %r9, 0;
    mov.f32 %f7, 0f00000000;
    @!%p4 bra DQ8P_EXPD;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r22, 0;
DQ8P_EXP:
    setp.ge.u32 %p5, %r22, %r53;
    @%p5 bra DQ8P_EXPD;
    mad.lo.u32 %r62, %r22, 4, %r15;
    ld.shared.f32 %f6, [%r62];
    sub.f32 %f6, %f6, %f4;
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f6, %f6;
    st.shared.f32 [%r62], %f6;
    add.f32 %f5, %f5, %f6;
    add.u32 %r22, %r22, 1;
    bra DQ8P_EXP;
DQ8P_EXPD:
    div.rn.f32 %f7, 0f3F800000, %f5;
    @!%p4 bra DQ8P_NORMD;
    mov.u32 %r25, 0;
DQ8P_NORM:
    setp.ge.u32 %p5, %r25, %r53;
    @%p5 bra DQ8P_NORMD;
    mad.lo.u32 %r62, %r25, 4, %r15;
    ld.shared.f32 %f11, [%r62];
    mul.f32 %f11, %f11, %f7;
    @%p14 bra DQ8P_NORMW;
    add.u32 %r26, %r25, %r51;
    mul.lo.u32 %r26, %r26, %r1;
    add.u32 %r26, %r26, %r11;
    mul.wide.u32 %rd20, %r26, 4;
    add.s64 %rd21, %rd30, %rd20;
    ld.global.f32 %f12, [%rd21];
    mul.f32 %f11, %f11, %f12;
DQ8P_NORMW:
    st.shared.f32 [%r62], %f11;
    add.u32 %r25, %r25, 1;
    bra DQ8P_NORM;
DQ8P_NORMD:
    bar.sync 0;
    mov.u32 %r24, %r9;
DQ8P_V1:
    setp.ge.u32 %p6, %r24, %r0;
    @%p6 bra DQ8P_V1D;
    mov.f32 %f10, 0f00000000;
    mov.u32 %r25, 0;
DQ8P_V2:
    setp.ge.u32 %p7, %r25, %r53;
    @%p7 bra DQ8P_V2D;
    mad.lo.u32 %r62, %r25, 4, %r15;
    ld.shared.f32 %f11, [%r62];
    add.u32 %r61, %r25, %r51;
    mul.wide.u32 %rd22, %r61, %r33;
    add.s64 %rd23, %rd8, %rd22;
    @%p22 bra DQ8P_V2Q6;
    @%p14 bra DQ8P_V2Q4;
    mul.wide.u32 %rd40, %r24, 1;
    add.s64 %rd41, %rd23, %rd40;
    ld.global.u8 %r28, [%rd41];
    shl.b32 %r28, %r28, 24;
    shr.s32 %s2, %r28, 24;
    cvt.rn.f32.s32 %f13, %s2;
    bra DQ8P_V2A;
DQ8P_V2Q4:
    shr.u32 %r27, %r24, 1;
    mul.wide.u32 %rd40, %r27, 1;
    add.s64 %rd41, %rd23, %rd40;
    ld.global.u8 %r28, [%rd41];
    and.b32 %r29, %r24, 1;
    shl.b32 %r29, %r29, 2;
    shr.u32 %r28, %r28, %r29;
    and.b32 %r28, %r28, 15;
    sub.s32 %s2, %r28, 8;
    cvt.rn.f32.s32 %f13, %s2;
    mul.lo.u32 %r43, %r61, %r59;
    add.u32 %r43, %r43, %r60;
    shr.u32 %r44, %r24, 5;
    add.u32 %r43, %r43, %r44;
    mul.wide.u32 %rd44, %r43, 4;
    add.s64 %rd44, %rd44, %rd30;
    ld.global.f32 %f16, [%rd44];
    mul.f32 %f13, %f13, %f16;
    bra DQ8P_V2A;
DQ8P_V2Q6:
    // r61 carries the absolute key position t; r24 is the output column
    shr.u32 %r55, %r0, 1;
    shr.u32 %r56, %r0, 2;
    add.u32 %r55, %r55, %r56;            // rowbytes
    mul.lo.u32 %r56, %r1, %r55;
    mul.lo.u32 %r62, %r61, %r56;         // t*nkv*rowbytes
    mul.lo.u32 %r56, %r11, %r55;
    add.u32 %r62, %r62, %r56;            // row base
    shr.u32 %r56, %r24, 1;
    add.u32 %r56, %r56, %r62;
    mul.wide.u32 %rd40, %r56, 1;
    add.s64 %rd41, %rd7, %rd40;
    ld.global.u8 %r63, [%rd41];
    shr.u32 %r56, %r0, 1;
    shr.u32 %r55, %r24, 2;
    add.u32 %r55, %r55, %r56;
    add.u32 %r55, %r55, %r62;
    mul.wide.u32 %rd40, %r55, 1;
    add.s64 %rd41, %rd7, %rd40;
    ld.global.u8 %r56, [%rd41];
    and.b32 %r55, %r24, 1;
    shl.b32 %r55, %r55, 2;
    shr.u32 %r63, %r63, %r55;
    and.b32 %r63, %r63, 15;
    and.b32 %r55, %r24, 3;
    shl.b32 %r55, %r55, 1;
    shr.u32 %r56, %r56, %r55;
    and.b32 %r56, %r56, 3;
    shl.b32 %r56, %r56, 4;
    or.b32 %r63, %r63, %r56;
    sub.s32 %s2, %r63, 32;
    cvt.rn.f32.s32 %f13, %s2;
    shr.u32 %r55, %r24, 5;
    mad.lo.u32 %r56, %r61, %r59, %r60;
    add.u32 %r56, %r56, %r55;
    mul.wide.u32 %rd40, %r56, 4;
    add.s64 %rd40, %rd40, %rd30;
    ld.global.f32 %f16, [%rd40];
    mul.f32 %f13, %f13, %f16;
    bra DQ8P_V2A;
DQ8P_V2A:
    fma.rn.f32 %f10, %f11, %f13, %f10;
    add.u32 %r25, %r25, 1;
    bra DQ8P_V2;
DQ8P_V2D:
    add.u32 %r27, %r24, %r0;
    mul.wide.u32 %rd42, %r27, 4;
    add.s64 %rd43, %rd2, %rd42;
    ld.global.f32 %f13, [%rd43];
    neg.f32 %f14, %f13;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;
    add.f32 %f14, %f14, 0f3F800000;
    selp.f32 %f15, %f13, 0f3F800000, %psw;
    div.rn.f32 %f15, %f15, %f14;
    mul.f32 %f10, %f10, %f15;
    ld.param.u64 %rd44, [part_ptr];
    mul.lo.u32 %r28, %r6, %r3;
    add.u32 %r28, %r28, %r10;
    mul.lo.u32 %r28, %r28, %r0;
    add.u32 %r28, %r28, %r24;
    mul.wide.u32 %rd45, %r28, 4;
    add.s64 %rd46, %rd44, %rd45;
    @%p0 st.global.f32 [%rd46], %f10;
    add.u32 %r24, %r24, 32;
    bra DQ8P_V1;
DQ8P_V1D:
    setp.ne.u32 %p17, %r9, 0;
    @%p17 bra DQ8P_END;
    mul.lo.u32 %r28, %r6, %r3;
    add.u32 %r28, %r28, %r10;
    mul.lo.u32 %r28, %r28, 2;
    mul.wide.u32 %rd45, %r28, 4;
    ld.param.u64 %rd47, [ml_ptr];
    add.s64 %rd45, %rd47, %rd45;
    st.global.f32 [%rd45], %f4;
    add.s64 %rd46, %rd45, 4;
    st.global.f32 [%rd46], %f5;
    bra DQ8P_END;

    // Chunks past the current position write a neutral partial.
DQ8P_EMPTY:
    mul.lo.u32 %r28, %r6, %r3;
    add.u32 %r28, %r28, %r10;
    mul.lo.u32 %r28, %r28, %r0;
    add.u32 %r28, %r28, %r9;
    ld.param.u64 %rd44, [part_ptr];
    mov.u32 %r57, 0;
DQ8P_E0:
    setp.ge.u32 %p16, %r57, %r0;
    @%p16 bra DQ8P_E1;
    mul.wide.u32 %rd45, %r28, 4;
    add.s64 %rd46, %rd44, %rd45;
    st.global.f32 [%rd46], 0f00000000;
    add.u32 %r28, %r28, 32;
    add.u32 %r57, %r57, 32;
    bra DQ8P_E0;
DQ8P_E1:
    setp.ne.u32 %p17, %r9, 0;
    @%p17 bra DQ8P_END;
    mul.lo.u32 %r28, %r6, %r3;
    add.u32 %r28, %r28, %r10;
    mul.lo.u32 %r28, %r28, 2;
    mul.wide.u32 %rd45, %r28, 4;
    ld.param.u64 %rd47, [ml_ptr];
    add.s64 %rd45, %rd47, %rd45;
    st.global.f32 [%rd45], 0fF149F2CA;
    add.s64 %rd46, %rd45, 4;
    st.global.f32 [%rd46], 0f00000000;
DQ8P_END:
    ret;
}

.visible .entry attn_merge_q8(
    .param .u64 part_ptr,
    .param .u64 ml_ptr,
    .param .u64 out_ptr,
    .param .u32 hd,
    .param .u32 nhead,
    .param .u32 nchunks
)
{
    .reg .u32 %r<24>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;
    ld.param.u32 %r0, [hd];
    ld.param.u32 %r1, [nhead];
    ld.param.u32 %r2, [nchunks];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    ld.param.u64 %rd0, [part_ptr];
    ld.param.u64 %rd1, [ml_ptr];
    ld.param.u64 %rd2, [out_ptr];
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 ret;
    mov.f32 %f0, 0fF149F2CA;
    mov.u32 %r5, 0;
DQM_M:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra DQM_MD;
    mul.lo.u32 %r6, %r5, %r1;
    add.u32 %r6, %r6, %r3;
    mul.lo.u32 %r6, %r6, 2;
    mul.wide.u32 %rd3, %r6, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    max.f32 %f0, %f0, %f1;
    add.u32 %r5, %r5, 1;
    bra DQM_M;
DQM_MD:
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r5, 0;
DQM_S:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra DQM_SD;
    mul.lo.u32 %r6, %r5, %r1;
    add.u32 %r6, %r6, %r3;
    mul.lo.u32 %r7, %r6, 2;
    mul.wide.u32 %rd3, %r7, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    sub.f32 %f4, %f1, %f0;
    mul.f32 %f4, %f4, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.s64 %rd5, %rd4, 4;
    ld.global.f32 %f5, [%rd5];
    mul.f32 %f5, %f5, %f4;
    add.f32 %f2, %f2, %f5;
    mul.lo.u32 %r7, %r6, %r0;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd6, %r7, 4;
    add.s64 %rd7, %rd0, %rd6;
    ld.global.f32 %f6, [%rd7];
    fma.rn.f32 %f3, %f6, %f5, %f3;
    add.u32 %r5, %r5, 1;
    bra DQM_S;
DQM_SD:
    div.rn.f32 %f7, %f3, %f2;
    mul.lo.u32 %r6, %r3, %r0;
    add.u32 %r6, %r6, %r4;
    mul.wide.u32 %rd8, %r6, 4;
    add.s64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f7;
    ret;
}
"""
L.extend(_Q8_SRC.splitlines())
e("")


# ---------------------------------------------------------- argmax_f32 -----
e(".visible .entry argmax_f32(")
e("    .param .u64 x_ptr,")
e("    .param .u64 val_ptr,")
e("    .param .u64 idx_ptr,")
e("    .param .u32 n")
e(")")
e("{")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<16>;")
e("    .reg .pred %p<8>;")
e("    ld.param.u32 %r0, [n];")
e("    ld.param.u64 %rd0, [x_ptr];")
e("    ld.param.u64 %rd1, [val_ptr];")
e("    ld.param.u64 %rd2, [idx_ptr];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.f32 %f0, 0fFF800000;")          # best value of this lane
e("    mov.u32 %r2, 0;")                   # best index of this lane
e("    mov.u32 %r3, %r1;")                 # i = lane
e("ARL:")
e("    setp.ge.u32 %p1, %r3, %r0;")
e("    @%p1 bra ARD;")
e("    mul.wide.u32 %rd3, %r3, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    ld.global.f32 %f1, [%rd4];")
e("    setp.gt.f32 %p2, %f1, %f0;")
e("    @%p2 mov.f32 %f0, %f1;")
e("    @%p2 mov.u32 %r2, %r3;")
e("    add.u32 %r3, %r3, 32;")
e("    bra ARL;")
e("ARD:")
# Butterfly all-reduce over (value, index) pairs. Both registers travel
# together: a lane takes the partner's pair only when its value is larger,
# or equal and its index is smaller. (bfly_ord is NOT usable here: it
# re-derives the value from a lane id, while our index is a global element
# index.)
for off in (16, 8, 4, 2, 1):
    e("    mov.b32 %r4, %f0;")
    e(f"    shfl.sync.bfly.b32 %r5, %r4, {off}, 0x1f, 0xffffffff;")
    e("    mov.b32 %f2, %r5;")
    e(f"    shfl.sync.bfly.b32 %r6, %r2, {off}, 0x1f, 0xffffffff;")
    e("    setp.gt.f32 %p3, %f2, %f0;")
    e("    setp.eq.f32 %p4, %f2, %f0;")
    e("    setp.lt.u32 %p5, %r6, %r2;")
    e("    and.pred %p4, %p4, %p5;")
    e("    or.pred %p3, %p3, %p4;")
    e("    @%p3 mov.f32 %f0, %f2;")
    e("    @%p3 mov.u32 %r2, %r6;")
e("    setp.eq.u32 %p0, %r1, 0;")
e("    @!%p0 bra AREND;")
e("    st.global.f32 [%rd1], %f0;")
e("    st.global.u32 [%rd2], %r2;")
e("AREND:")
e("    ret;")
e("}")
e("")

# Two-stage argmax for large vocabularies, bit-identical to argmax_f32:
# stage 1 reduces one strided slice per CTA (NP CTAs x 256 threads) to a
# single (val, idx) partial; stage 2 merges the partials in one warp. Every
# level applies the same rule as argmax_f32 — strictly-greater scan keeps
# the smallest index among equal values, and the butterfly merge takes a
# partner only when its value is larger or equal with a smaller index — so
# the winner is always the global maximum with the smallest index.
e(".visible .entry argmax_part_f32(")
e("    .param .u64 x_ptr,")
e("    .param .u64 part_ptr,")
e("    .param .u32 n")
e(")")
e("{")
e("    .shared .align 4 .f32 amv[8];")
e("    .shared .align 4 .u32 ami[8];")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<16>;")
e("    .reg .pred %p<16>;")
e("    ld.param.u32 %r0, [n];")
e("    ld.param.u64 %rd0, [x_ptr];")
e("    ld.param.u64 %rd1, [part_ptr];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.u32 %r2, %ctaid.x;")
e("    mov.u32 %r3, %ntid.x;")
e("    mov.u32 %r4, %nctaid.x;")
e("    mul.lo.u32 %r5, %r3, %r4;")           # global stride
e("    mad.lo.u32 %r6, %r2, %r3, %r1;")      # i = cta * 256 + tid
e("    mov.f32 %f0, 0fFF800000;")
e("    mov.u32 %r7, 0;")
e("AML:")
e("    setp.ge.u32 %p1, %r6, %r0;")
e("    @%p1 bra AMD;")
e("    mul.wide.u32 %rd3, %r6, 4;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    ld.global.f32 %f1, [%rd4];")
e("    setp.gt.f32 %p2, %f1, %f0;")
e("    @%p2 mov.f32 %f0, %f1;")
e("    @%p2 mov.u32 %r7, %r6;")
e("    add.u32 %r6, %r6, %r5;")
e("    bra AML;")
e("AMD:")
for off in (16, 8, 4, 2, 1):
    e("    mov.b32 %r8, %f0;")
    e(f"    shfl.sync.bfly.b32 %r9, %r8, {off}, 0x1f, 0xffffffff;")
    e("    mov.b32 %f2, %r9;")
    e(f"    shfl.sync.bfly.b32 %r10, %r7, {off}, 0x1f, 0xffffffff;")
    e("    setp.gt.f32 %p3, %f2, %f0;")
    e("    setp.eq.f32 %p4, %f2, %f0;")
    e("    setp.lt.u32 %p5, %r10, %r7;")
    e("    and.pred %p4, %p4, %p5;")
    e("    or.pred %p3, %p3, %p4;")
    e("    @%p3 mov.f32 %f0, %f2;")
    e("    @%p3 mov.u32 %r7, %r10;")
e("    shr.u32 %r9, %r1, 5;")                # warp id
e("    and.b32 %r11, %r1, 31;")              # lane
e("    mov.u32 %r12, amv;")
e("    mad.lo.u32 %r13, %r9, 4, %r12;")
e("    setp.eq.u32 %p6, %r11, 0;")
e("    @%p6 st.shared.f32 [%r13], %f0;")
e("    mov.u32 %r14, ami;")
e("    mad.lo.u32 %r15, %r9, 4, %r14;")
e("    @%p6 st.shared.u32 [%r15], %r7;")
e("    bar.sync 0;")
e("    setp.ne.u32 %p7, %r1, 0;")
e("    @%p7 bra AME;")
# thread 0 merges the 8 warp partials with the same rule, then writes this
# CTA's partial (8 bytes: f32 value, u32 index)
e("    mov.f32 %f3, 0fFF800000;")
e("    mov.u32 %r16, 0;")
e("    mov.u32 %r17, 0;")
e("AMW:")
e("    setp.ge.u32 %p8, %r17, 8;")
e("    @%p8 bra AMWD;")
e("    mov.u32 %r12, amv;")
e("    mad.lo.u32 %r13, %r17, 4, %r12;")
e("    ld.shared.f32 %f4, [%r13];")
e("    mov.u32 %r14, ami;")
e("    mad.lo.u32 %r15, %r17, 4, %r14;")
e("    ld.shared.u32 %r18, [%r15];")
e("    setp.gt.f32 %p9, %f4, %f3;")
e("    setp.eq.f32 %p10, %f4, %f3;")
e("    setp.lt.u32 %p11, %r18, %r16;")
e("    and.pred %p10, %p10, %p11;")
e("    or.pred %p9, %p9, %p10;")
e("    @%p9 mov.f32 %f3, %f4;")
e("    @%p9 mov.u32 %r16, %r18;")
e("    add.u32 %r17, %r17, 1;")
e("    bra AMW;")
e("AMWD:")
e("    mul.wide.u32 %rd5, %r2, 8;")
e("    add.s64 %rd6, %rd1, %rd5;")
e("    st.global.f32 [%rd6], %f3;")
e("    st.global.u32 [%rd6+4], %r16;")
e("AME:")
e("    ret;")
e("}")
e("")

e(".visible .entry argmax_merge_f32(")
e("    .param .u64 part_ptr,")
e("    .param .u64 val_ptr,")
e("    .param .u64 idx_ptr,")
e("    .param .u32 n")
e(")")
e("{")
e("    .reg .u32 %r<32>;")
e("    .reg .u64 %rd<16>;")
e("    .reg .f32 %f<16>;")
e("    .reg .pred %p<8>;")
e("    ld.param.u32 %r0, [n];")
e("    ld.param.u64 %rd0, [part_ptr];")
e("    ld.param.u64 %rd1, [val_ptr];")
e("    ld.param.u64 %rd2, [idx_ptr];")
e("    mov.u32 %r1, %tid.x;")
e("    mov.f32 %f0, 0fFF800000;")
e("    mov.u32 %r2, -1;")                    # sentinel idx: never wins a tie
e("    mov.u32 %r3, %r1;")
e("MGL:")
e("    setp.ge.u32 %p1, %r3, %r0;")
e("    @%p1 bra MGD;")
e("    mul.wide.u32 %rd3, %r3, 8;")
e("    add.s64 %rd4, %rd0, %rd3;")
e("    ld.global.f32 %f1, [%rd4];")
e("    ld.global.u32 %r4, [%rd4+4];")
e("    setp.gt.f32 %p2, %f1, %f0;")
e("    setp.eq.f32 %p3, %f1, %f0;")
e("    setp.lt.u32 %p4, %r4, %r2;")
e("    and.pred %p3, %p3, %p4;")
e("    or.pred %p2, %p2, %p3;")
e("    @%p2 mov.f32 %f0, %f1;")
e("    @%p2 mov.u32 %r2, %r4;")
e("    add.u32 %r3, %r3, 32;")
e("    bra MGL;")
e("MGD:")
for off in (16, 8, 4, 2, 1):
    e("    mov.b32 %r5, %f0;")
    e(f"    shfl.sync.bfly.b32 %r6, %r5, {off}, 0x1f, 0xffffffff;")
    e("    mov.b32 %f2, %r6;")
    e(f"    shfl.sync.bfly.b32 %r7, %r2, {off}, 0x1f, 0xffffffff;")
    e("    setp.gt.f32 %p5, %f2, %f0;")
    e("    setp.eq.f32 %p6, %f2, %f0;")
    e("    setp.lt.u32 %p7, %r7, %r2;")
    e("    and.pred %p6, %p6, %p7;")
    e("    or.pred %p5, %p5, %p6;")
    e("    @%p5 mov.f32 %f0, %f2;")
    e("    @%p5 mov.u32 %r2, %r7;")
e("    setp.eq.u32 %p0, %r1, 0;")
e("    @!%p0 bra MGEND;")
e("    st.global.f32 [%rd1], %f0;")
e("    st.global.u32 [%rd2], %r2;")
e("MGEND:")
e("    ret;")
e("}")
e("")


# ------------------------------------------------- paged KV prep ------------
# Write the prepped K/V of one token directly into a page row of the paged KV
# arena (`kv_pool_new_gpu`), resolving the page id through the device page
# table. Q is normalized + rotated in place exactly like attn_prep. Two entry
# points share the front half: f32 rows ([nkv][hd] floats) and packed q8 rows
# (nkv f32 scales followed by nkv*hd int8, padded to 4 bytes).
def _emit_paged_prep(name, pfx, q8):
    e(f".visible .entry {name}(")
    for p in ("q_ptr", "k_ptr", "v_ptr", "kblocks", "vblocks", "ktable",
              "vtable", "qwn_ptr", "kwn_ptr", "rope_ptr", "pos_ptr",
              "mpos_ptr"):
        e(f"    .param .u64 {p},")
    for p in ("s0", "s1", "s2", "hd", "nrot", "nhead", "nkv", "bpb", "B",
              "max_blocks"):
        e(f"    .param .u32 {p},")
    for p in ("kpage_stride", "vpage_stride", "row_stride", "qstride",
              "kstride", "vstride"):
        e(f"    .param .u64 {p},")
    e("    .param .f32 eps")
    e(")")
    e("{")
    e("    .shared .align 4 .f32 sh[1024];")
    e("    .shared .align 4 .f32 red[32];")
    e("    .reg .u32 %r<64>;")
    e("    .reg .u64 %rd<64>;")
    e("    .reg .f32 %f<48>;")
    e("    .reg .s32 %s<8>;")
    e("    .reg .pred %p<24>;")
    e("    .reg .u32 %mx<8>;")
    e("    .reg .u64 %mxd<2>;")
    e("    .reg .pred %mxp<8>;")
    e("    ld.param.u32 %r0, [hd];")
    e("    ld.param.u32 %r1, [nrot];")
    e("    ld.param.u32 %r2, [nhead];")
    e("    ld.param.u32 %r3, [nkv];")
    e("    ld.param.u32 %r35, [bpb];")
    e("    ld.param.u32 %r50, [max_blocks];")
    e("    mov.u32 %r5, %tid.x;")
    e("    mov.u32 %r48, %ctaid.x;")
    e("    add.u32 %r47, %r2, %r3;")          # nhead + nkv
    e("    div.u32 %r45, %r48, %r47;")        # sequence row b
    e("    rem.u32 %r6, %r48, %r47;")         # head index within the row
    e("    mul.lo.u32 %r46, %r45, %r50;")     # b * max_blocks (table base)
    e("    ld.param.u64 %rd32, [pos_ptr];")
    e("    mul.wide.u32 %rd54, %r45, 4;")
    e("    add.s64 %rd32, %rd32, %rd54;")
    e("    ld.global.u32 %r4, [%rd32];")
    e("    shr.u32 %r7, %r5, 5;")
    e("    and.b32 %r8, %r5, 31;")
    e("    setp.ge.u32 %p12, %r6, %r2;")
    e("    setp.lt.u32 %p0, %r6, %r2;")
    e(f"    @%p0 bra {pfx}_Q;")
    # ---- KV head setup: K src/weight and K page row destination ----------
    e("    ld.param.u64 %rd5, [k_ptr];")
    e("    ld.param.u64 %rd55, [kstride];")
    e("    cvt.u64.u32 %rd56, %r45;")
    e("    mul.lo.u64 %rd56, %rd56, %rd55;")
    e("    add.s64 %rd5, %rd5, %rd56;")
    e("    sub.u32 %r10, %r6, %r2;")
    e("    mul.lo.u32 %r11, %r10, %r0;")
    e("    mul.wide.u32 %rd6, %r11, 4;")
    e("    add.s64 %rd2, %rd5, %rd6;")
    e("    ld.param.u64 %rd3, [kwn_ptr];")
    e("    div.u32 %r12, %r4, %r35;")
    e("    add.u32 %r12, %r12, %r46;")
    e("    rem.u32 %r13, %r4, %r35;")
    e("    ld.param.u64 %rd7, [ktable];")
    e("    mul.wide.u32 %rd8, %r12, 4;")
    e("    add.s64 %rd7, %rd7, %rd8;")
    e("    ld.global.u32 %r14, [%rd7];")
    e("    cvt.u64.u32 %rd9, %r14;")
    e("    ld.param.u64 %rd10, [kpage_stride];")
    e("    mul.lo.u64 %rd9, %rd9, %rd10;")
    e("    ld.param.u64 %rd11, [kblocks];")
    e("    add.s64 %rd9, %rd11, %rd9;")
    e("    cvt.u64.u32 %rd12, %r13;")
    e("    ld.param.u64 %rd13, [row_stride];")
    e("    mul.lo.u64 %rd12, %rd12, %rd13;")
    e("    add.s64 %rd9, %rd9, %rd12;")          # K page row base
    e("    mov.u64 %rd34, %rd9;")               # keep for q8 quantise
    e("    mul.lo.u32 %r11, %r10, %r0;")
    e("    mul.wide.u32 %rd14, %r11, 4;")
    e("    add.s64 %rd4, %rd9, %rd14;")         # K head dst (f32)
    e(f"    bra {pfx}_RMS;")
    # ---- Q head setup ----------------------------------------------------
    e(f"{pfx}_Q:")
    e("    ld.param.u64 %rd0, [q_ptr];")
    e("    ld.param.u64 %rd55, [qstride];")
    e("    cvt.u64.u32 %rd56, %r45;")
    e("    mul.lo.u64 %rd56, %rd56, %rd55;")
    e("    add.s64 %rd0, %rd0, %rd56;")
    e("    mul.lo.u32 %r9, %r6, %r0;")
    e("    shl.b32 %r9, %r9, 1;")
    e("    mul.wide.u32 %rd1, %r9, 4;")
    e("    add.s64 %rd2, %rd0, %rd1;")
    e("    ld.param.u64 %rd3, [qwn_ptr];")
    e("    mov.u64 %rd4, %rd2;")
    # ---- RMSNorm into shared --------------------------------------------
    e(f"{pfx}_RMS:")
    e("    mov.f32 %f0, 0f00000000;")
    e("    mov.u32 %r15, %r5;")
    e(f"{pfx}_L:")
    e("    setp.ge.u32 %p1, %r15, %r0;")
    e(f"    @%p1 bra {pfx}_D;")
    e("    mul.wide.u32 %rd15, %r15, 4;")
    e("    add.s64 %rd16, %rd2, %rd15;")
    e("    ld.global.f32 %f1, [%rd16];")
    e("    fma.rn.f32 %f0, %f1, %f1, %f0;")
    e("    add.u32 %r15, %r15, 256;")
    e(f"    bra {pfx}_L;")
    e(f"{pfx}_D:")
    bfly(0, 2, 40, 41)
    e("    setp.eq.u32 %p2, %r8, 0;")
    e("    mov.u32 %r16, red;")
    e("    mad.lo.u32 %r17, %r7, 4, %r16;")
    e("    @%p2 st.shared.f32 [%r17], %f0;")
    e("    bar.sync 0;")
    e("    setp.ne.u32 %p3, %r7, 0;")
    e(f"    @%p3 bra {pfx}_W;")
    e("    mov.f32 %f3, 0f00000000;")
    e("    mad.lo.u32 %r17, %r8, 4, %r16;")
    e("    setp.lt.u32 %p4, %r8, 8;")
    e("    @%p4 ld.shared.f32 %f3, [%r17];")
    bfly(3, 2, 40, 41)
    e("    setp.eq.u32 %p5, %r8, 0;")
    e("    @%p5 st.shared.f32 [%r16], %f3;")
    e(f"{pfx}_W:")
    e("    bar.sync 0;")
    e("    mov.u32 %r18, red;")
    e("    ld.shared.f32 %f4, [%r18];")
    e("    cvt.rn.f32.u32 %f5, %r0;")
    e("    div.rn.f32 %f6, %f4, %f5;")
    e("    ld.param.f32 %f7, [eps];")
    e("    add.f32 %f6, %f6, %f7;")
    e("    rsqrt.approx.f32 %f6, %f6;")
    e("    mov.u32 %r19, %r5;")
    e(f"{pfx}_N:")
    e("    setp.ge.u32 %p6, %r19, %r0;")
    e(f"    @%p6 bra {pfx}_ND;")
    e("    mul.wide.u32 %rd15, %r19, 4;")
    e("    add.s64 %rd16, %rd2, %rd15;")
    e("    add.s64 %rd17, %rd3, %rd15;")
    e("    ld.global.f32 %f8, [%rd16];")
    e("    ld.global.f32 %f9, [%rd17];")
    e("    mul.f32 %f8, %f8, %f6;")
    e("    mul.f32 %f8, %f8, %f9;")
    e("    mov.u32 %r20, sh;")
    e("    mad.lo.u32 %r21, %r19, 4, %r20;")
    e("    st.shared.f32 [%r21], %f8;")
    e("    add.u32 %r19, %r19, 256;")
    e(f"    bra {pfx}_N;")
    e(f"{pfx}_ND:")
    e("    bar.sync 0;")
    e("    shr.u32 %r22, %r1, 1;")
    e("    mov.u32 %r21, %r5;")
    e(f"{pfx}_R:")
    e("    setp.ge.u32 %p7, %r21, %r0;")
    e(f"    @%p7 bra {pfx}_RD;")
    e("    setp.lt.u32 %p8, %r21, %r22;")
    e(f"    @!%p8 bra {pfx}_COPY;")
    e("    mov.u32 %r24, sh;")
    e("    mad.lo.u32 %r25, %r21, 4, %r24;")
    e("    ld.shared.f32 %f10, [%r25];")
    e("    add.u32 %r26, %r21, %r22;")
    e("    mad.lo.u32 %r27, %r26, 4, %r24;")
    e("    ld.shared.f32 %f11, [%r27];")
    e("    ld.param.u64 %rd18, [rope_ptr];")
    e("    mov.u32 %mx4, %r4;")
    mrope_sel(pfx, "%r45")
    e("    mul.lo.u32 %r28, %mx4, %r1;")
    e("    add.u32 %r28, %r28, %r21;")
    e("    mul.wide.u32 %rd19, %r28, 4;")
    e("    add.s64 %rd19, %rd18, %rd19;")
    e("    ld.global.f32 %f12, [%rd19];")
    e("    add.u32 %r29, %r28, %r22;")
    e("    mul.wide.u32 %rd20, %r29, 4;")
    e("    add.s64 %rd20, %rd18, %rd20;")
    e("    ld.global.f32 %f13, [%rd20];")
    e("    mul.f32 %f14, %f10, %f12;")
    e("    mul.f32 %f15, %f11, %f13;")
    e("    sub.f32 %f14, %f14, %f15;")
    e("    mul.f32 %f15, %f10, %f13;")
    e("    mul.f32 %f16, %f11, %f12;")
    e("    add.f32 %f15, %f15, %f16;")
    if q8:
        # KV rows stay in shared for quantisation; Q rows go back to q_ptr.
        e("    mov.u32 %r24, sh;")
        e("    mad.lo.u32 %r25, %r21, 4, %r24;")
        e("    st.shared.f32 [%r25], %f14;")
        e("    add.u32 %r26, %r21, %r22;")
        e("    mad.lo.u32 %r27, %r26, 4, %r24;")
        e("    st.shared.f32 [%r27], %f15;")
        e("    mul.wide.u32 %rd21, %r21, 4;")
        e("    add.s64 %rd22, %rd4, %rd21;")
        e("    @!%p12 st.global.f32 [%rd22], %f14;")
        e("    add.u32 %r26, %r21, %r22;")
        e("    mul.wide.u32 %rd23, %r26, 4;")
        e("    add.s64 %rd24, %rd4, %rd23;")
        e("    @!%p12 st.global.f32 [%rd24], %f15;")
    else:
        e("    mul.wide.u32 %rd21, %r21, 4;")
        e("    add.s64 %rd22, %rd4, %rd21;")
        e("    st.global.f32 [%rd22], %f14;")
        e("    add.u32 %r26, %r21, %r22;")
        e("    mul.wide.u32 %rd23, %r26, 4;")
        e("    add.s64 %rd24, %rd4, %rd23;")
        e("    st.global.f32 [%rd24], %f15;")
    e(f"    bra {pfx}_NEXT;")
    e(f"{pfx}_COPY:")
    e("    setp.lt.u32 %p9, %r21, %r1;")
    e(f"    @%p9 bra {pfx}_NEXT;")
    if q8:
        e("    @%p12 bra " + pfx + "_NEXT;")     # KV tail already in shared
    e("    mov.u32 %r24, sh;")
    e("    mad.lo.u32 %r25, %r21, 4, %r24;")
    e("    ld.shared.f32 %f10, [%r25];")
    e("    mul.wide.u32 %rd21, %r21, 4;")
    e("    add.s64 %rd22, %rd4, %rd21;")
    e("    st.global.f32 [%rd22], %f10;")
    e(f"{pfx}_NEXT:")
    e("    add.u32 %r21, %r21, 256;")
    e(f"    bra {pfx}_R;")
    e(f"{pfx}_RD:")
    if not q8:
        # KV blocks also copy V into the V page row (plain f32).
        e("    setp.lt.u32 %p10, %r6, %r2;")
        e(f"    @%p10 bra {pfx}_END;")
        e("    sub.u32 %r10, %r6, %r2;")
        e("    mul.lo.u32 %r11, %r10, %r0;")
        e("    ld.param.u64 %rd15, [v_ptr];")
        e("    ld.param.u64 %rd55, [vstride];")
        e("    cvt.u64.u32 %rd56, %r45;")
        e("    mul.lo.u64 %rd56, %rd56, %rd55;")
        e("    add.s64 %rd15, %rd15, %rd56;")
        e("    mul.wide.u32 %rd16, %r11, 4;")
        e("    add.s64 %rd25, %rd15, %rd16;")
        e("    div.u32 %r12, %r4, %r35;")
        e("    add.u32 %r12, %r12, %r46;")
        e("    rem.u32 %r13, %r4, %r35;")
        e("    ld.param.u64 %rd17, [vtable];")
        e("    mul.wide.u32 %rd18, %r12, 4;")
        e("    add.s64 %rd17, %rd17, %rd18;")
        e("    ld.global.u32 %r14, [%rd17];")
        e("    cvt.u64.u32 %rd19, %r14;")
        e("    ld.param.u64 %rd20, [vpage_stride];")
        e("    mul.lo.u64 %rd19, %rd19, %rd20;")
        e("    ld.param.u64 %rd21, [vblocks];")
        e("    add.s64 %rd19, %rd21, %rd19;")
        e("    cvt.u64.u32 %rd22, %r13;")
        e("    ld.param.u64 %rd23, [row_stride];")
        e("    mul.lo.u64 %rd22, %rd22, %rd23;")
        e("    add.s64 %rd19, %rd19, %rd22;")
        e("    mul.wide.u32 %rd24, %r11, 4;")
        e("    add.s64 %rd27, %rd19, %rd24;")
        e("    mov.u32 %r31, %r5;")
        e(f"{pfx}_V:")
        e("    setp.ge.u32 %p11, %r31, %r0;")
        e(f"    @%p11 bra {pfx}_END;")
        e("    mul.wide.u32 %rd28, %r31, 4;")
        e("    add.s64 %rd29, %rd25, %rd28;")
        e("    add.s64 %rd30, %rd27, %rd28;")
        e("    ld.global.f32 %f17, [%rd29];")
        e("    st.global.f32 [%rd30], %f17;")
        e("    add.u32 %r31, %r31, 256;")
        e(f"    bra {pfx}_V;")
        e(f"{pfx}_END:")
        e("    ret;")
        e("}")
        e("")
        return

    # ---- packed q8: quantise K and V rows into the page rows -------------
    e("    setp.lt.u32 %p10, %r6, %r2;")
    e(f"    @%p10 bra {pfx}_END;")
    e("    bar.sync 0;")

    def bfmax():
        for ln in _BF_MAX5.splitlines():
            e(ln)

    # K: absmax over shared
    e("    mov.f32 %f20, 0f00000000;")
    e("    mov.u32 %r33, %r5;")
    e(f"{pfx}_KMAX:")
    e("    setp.ge.u32 %p7, %r33, %r0;")
    e(f"    @%p7 bra {pfx}_KMAXD;")
    e("    mov.u32 %r34, sh;")
    e("    mad.lo.u32 %r36, %r33, 4, %r34;")
    e("    ld.shared.f32 %f21, [%r36];")
    e("    abs.f32 %f21, %f21;")
    e("    max.f32 %f20, %f20, %f21;")
    e("    add.u32 %r33, %r33, 256;")
    e(f"    bra {pfx}_KMAX;")
    e(f"{pfx}_KMAXD:")
    bfmax()
    e("    setp.eq.u32 %p2, %r8, 0;")
    e("    mov.u32 %r37, red;")
    e("    mad.lo.u32 %r38, %r7, 4, %r37;")
    e("    @%p2 st.shared.f32 [%r38], %f20;")
    e("    bar.sync 0;")
    e("    setp.ne.u32 %p3, %r7, 0;")
    e(f"    @%p3 bra {pfx}_KS;")
    e("    mov.f32 %f20, 0f00000000;")
    e("    mad.lo.u32 %r38, %r8, 4, %r37;")
    e("    setp.lt.u32 %p4, %r8, 8;")
    e("    @%p4 ld.shared.f32 %f20, [%r38];")
    bfmax()
    e("    setp.eq.u32 %p5, %r8, 0;")
    e("    @%p5 st.shared.f32 [%r37], %f20;")
    e(f"{pfx}_KS:")
    e("    bar.sync 0;")
    e("    ld.shared.f32 %f22, [%r37];")
    e("    bar.sync 0;")          # keep red intact until every warp read it
    e("    setp.eq.f32 %p6, %f22, 0f00000000;")
    e("    div.rn.f32 %f24, 0f42FE0000, %f22;")
    e("    @%p6 mov.f32 %f24, 0f00000000;")
    e("    mov.f32 %f26, 0f3F800000;")
    e("    setp.eq.f32 %p11, %f24, 0f00000000;")
    e("    div.rn.f32 %f26, 0f3F800000, %f24;")
    e("    @%p11 mov.f32 %f26, 0f3F800000;")
    e("    sub.u32 %r31, %r6, %r2;")
    e("    mul.lo.u32 %r32, %r31, 4;")
    e("    cvt.u64.u32 %rd36, %r32;")
    e("    add.s64 %rd36, %rd34, %rd36;")
    e("    setp.eq.u32 %p13, %r5, 0;")
    e("    @%p13 st.global.f32 [%rd36], %f26;")
    e("    mul.lo.u32 %r39, %r3, 4;")
    e("    mul.lo.u32 %r42, %r31, %r0;")
    e("    add.u32 %r39, %r39, %r42;")
    e("    cvt.u64.u32 %rd37, %r39;")
    e("    add.s64 %rd37, %rd34, %rd37;")
    e("    mov.u32 %r43, %r5;")
    e(f"{pfx}_KQ:")
    e("    setp.ge.u32 %p7, %r43, %r0;")
    e(f"    @%p7 bra {pfx}_KQD;")
    e("    mov.u32 %r34, sh;")
    e("    mad.lo.u32 %r36, %r43, 4, %r34;")
    e("    ld.shared.f32 %f27, [%r36];")
    e("    mul.f32 %f27, %f27, %f24;")
    e("    cvt.rni.s32.f32 %s1, %f27;")
    e("    max.s32 %s1, %s1, -127;")
    e("    min.s32 %s1, %s1, 127;")
    e("    and.b32 %r44, %s1, 255;")
    e("    cvt.u64.u32 %rd38, %r43;")
    e("    add.s64 %rd39, %rd37, %rd38;")
    e("    st.global.u8 [%rd39], %r44;")
    e("    add.u32 %r43, %r43, 256;")
    e(f"    bra {pfx}_KQ;")
    e(f"{pfx}_KQD:")

    # V: page row base, source row, absmax and quantise
    e("    sub.u32 %r31, %r6, %r2;")
    e("    div.u32 %r33, %r4, %r35;")
    e("    add.u32 %r33, %r33, %r46;")
    e("    rem.u32 %r36, %r4, %r35;")
    e("    ld.param.u64 %rd40, [vtable];")
    e("    mul.wide.u32 %rd41, %r33, 4;")
    e("    add.s64 %rd40, %rd40, %rd41;")
    e("    ld.global.u32 %r37, [%rd40];")
    e("    cvt.u64.u32 %rd42, %r37;")
    e("    ld.param.u64 %rd43, [vpage_stride];")
    e("    mul.lo.u64 %rd42, %rd42, %rd43;")
    e("    ld.param.u64 %rd44, [vblocks];")
    e("    add.s64 %rd42, %rd44, %rd42;")
    e("    cvt.u64.u32 %rd45, %r36;")
    e("    ld.param.u64 %rd46, [row_stride];")
    e("    mul.lo.u64 %rd45, %rd45, %rd46;")
    e("    add.s64 %rd42, %rd42, %rd45;")
    e("    ld.param.u64 %rd48, [v_ptr];")
    e("    ld.param.u64 %rd55, [vstride];")
    e("    cvt.u64.u32 %rd56, %r45;")
    e("    mul.lo.u64 %rd56, %rd56, %rd55;")
    e("    add.s64 %rd48, %rd48, %rd56;")
    e("    mul.lo.u32 %r38, %r31, %r0;")
    e("    mul.wide.u32 %rd49, %r38, 4;")
    e("    add.s64 %rd47, %rd48, %rd49;")
    e("    mov.f32 %f20, 0f00000000;")
    e("    mov.u32 %r43, %r5;")
    e(f"{pfx}_VMAX:")
    e("    setp.ge.u32 %p7, %r43, %r0;")
    e(f"    @%p7 bra {pfx}_VMAXD;")
    e("    mul.wide.u32 %rd50, %r43, 4;")
    e("    add.s64 %rd51, %rd47, %rd50;")
    e("    ld.global.f32 %f21, [%rd51];")
    e("    abs.f32 %f21, %f21;")
    e("    max.f32 %f20, %f20, %f21;")
    e("    add.u32 %r43, %r43, 256;")
    e(f"    bra {pfx}_VMAX;")
    e(f"{pfx}_VMAXD:")
    bfmax()
    e("    setp.eq.u32 %p2, %r8, 0;")
    e("    mov.u32 %r37, red;")
    e("    mad.lo.u32 %r38, %r7, 4, %r37;")
    e("    @%p2 st.shared.f32 [%r38], %f20;")
    e("    bar.sync 0;")
    e("    setp.ne.u32 %p3, %r7, 0;")
    e(f"    @%p3 bra {pfx}_VS;")
    e("    mov.f32 %f20, 0f00000000;")
    e("    mad.lo.u32 %r38, %r8, 4, %r37;")
    e("    setp.lt.u32 %p4, %r8, 8;")
    e("    @%p4 ld.shared.f32 %f20, [%r38];")
    bfmax()
    e("    setp.eq.u32 %p5, %r8, 0;")
    e("    @%p5 st.shared.f32 [%r37], %f20;")
    e(f"{pfx}_VS:")
    e("    bar.sync 0;")
    e("    ld.shared.f32 %f22, [%r37];")
    e("    bar.sync 0;")
    e("    setp.eq.f32 %p6, %f22, 0f00000000;")
    e("    div.rn.f32 %f24, 0f42FE0000, %f22;")
    e("    @%p6 mov.f32 %f24, 0f00000000;")
    e("    mov.f32 %f26, 0f3F800000;")
    e("    setp.eq.f32 %p11, %f24, 0f00000000;")
    e("    div.rn.f32 %f26, 0f3F800000, %f24;")
    e("    @%p11 mov.f32 %f26, 0f3F800000;")
    e("    mul.lo.u32 %r32, %r31, 4;")
    e("    cvt.u64.u32 %rd52, %r32;")
    e("    add.s64 %rd52, %rd42, %rd52;")
    e("    setp.eq.u32 %p13, %r5, 0;")
    e("    @%p13 st.global.f32 [%rd52], %f26;")
    e("    mul.lo.u32 %r39, %r3, 4;")
    e("    mul.lo.u32 %r42, %r31, %r0;")
    e("    add.u32 %r39, %r39, %r42;")
    e("    cvt.u64.u32 %rd53, %r39;")
    e("    add.s64 %rd53, %rd42, %rd53;")
    e("    mov.u32 %r43, %r5;")
    e(f"{pfx}_VQ:")
    e("    setp.ge.u32 %p7, %r43, %r0;")
    e(f"    @%p7 bra {pfx}_END;")
    e("    mul.wide.u32 %rd50, %r43, 4;")
    e("    add.s64 %rd51, %rd47, %rd50;")
    e("    ld.global.f32 %f27, [%rd51];")
    e("    mul.f32 %f27, %f27, %f24;")
    e("    cvt.rni.s32.f32 %s1, %f27;")
    e("    max.s32 %s1, %s1, -127;")
    e("    min.s32 %s1, %s1, 127;")
    e("    and.b32 %r44, %s1, 255;")
    e("    cvt.u64.u32 %rd38, %r43;")
    e("    add.s64 %rd39, %rd53, %rd38;")
    e("    st.global.u8 [%rd39], %r44;")
    e("    add.u32 %r43, %r43, 256;")
    e(f"    bra {pfx}_VQ;")
    e(f"{pfx}_END:")
    e("    ret;")
    e("}")
    e("")


_emit_paged_prep("attn_prep_paged_f32", "PGF", False)
_emit_paged_prep("attn_prep_paged_q8", "PQG", True)

# FlashAttention-style prefill read-out: stages a K/V tile for both KV heads in
# shared and keeps the softmax running in registers.  Specialised for the q8
# cache this model uses; the row kernel stays the general fallback.
from attn_tile import emit as _emit_attn_tile
from attn_paged import emit as _emit_attn_paged

L.extend(_emit_attn_tile())
L.extend(_emit_attn_paged())


# ------------------------------------------- gdn_r8 (prefill, 8 rows/warp) --
# Each warp keeps 8 rows of S (kdim=128) in registers across the whole chunk,
# sharing k, q, decay, and beta loads across all 8 rows and interleaving 4-way
# butterfly reductions (2.28x faster than R=1 W=4, regs=63, lmem=0 on sm_30).
def _emit_gdn_r8():
    R = 8
    base = 4 * R  # 32
    fk, fq = base, base + 4
    fdec, fbt, fosc = base + 8, base + 9, base + 10
    fv = list(range(base + 11, base + 11 + R))
    fd = list(range(base + 11 + R, base + 11 + 2 * R))
    ft = list(range(base + 11 + 2 * R, base + 11 + 3 * R))
    ftmp = list(range(base + 11 + 3 * R, base + 11 + 4 * R))
    nf = base + 11 + 4 * R
    def bfly_quad(rs, ts, xs):
        for off in (16, 8, 4, 2, 1):
            for i in range(4): e(f"    mov.b32 %r{xs[i]}, %f{rs[i]};")
            for i in range(4): e(f"    shfl.sync.bfly.b32 %r{xs[i]+4}, %r{xs[i]}, {off}, 0x1f, 0xffffffff;")
            for i in range(4):
                e(f"    mov.b32 %f{ts[i]}, %r{xs[i]+4};")
                e(f"    add.f32 %f{rs[i]}, %f{rs[i]}, %f{ts[i]};")
    e(".visible .entry gdn_r8(")
    e("    .param .u64 s_ptr, .param .u64 q_ptr, .param .u64 k_ptr, .param .u64 v_ptr,")
    e("    .param .u64 decay_ptr, .param .u64 beta_ptr, .param .u64 out_ptr,")
    e("    .param .u32 kdim, .param .u32 nheads, .param .u32 nkgroup, .param .u32 wpb, .param .u32 bph,")
    e("    .param .f32 oscale, .param .u32 ntok, .param .u64 qstride, .param .u64 dstride, .param .u64 ostride)")
    e("{")
    e(f"    .reg .u32 %r<48>; .reg .u64 %rd<36>; .reg .f32 %f<{nf}>; .reg .pred %p<6>;")
    e("    ld.param.u32 %r0, [kdim]; ld.param.u32 %r1, [nheads]; ld.param.u32 %r2, [wpb]; ld.param.u32 %r3, [bph];")
    e("    mov.u32 %r4, %tid.x; mov.u32 %r5, %ctaid.x;")
    e("    shr.u32 %r6, %r4, 5; and.b32 %r7, %r4, 31;")
    e("    div.u32 %r8, %r5, %r3; rem.u32 %r9, %r5, %r3;")
    e("    mul.lo.u32 %r10, %r9, %r2; add.u32 %r11, %r10, %r6; shl.b32 %r11, %r11, 3;")
    e("    shl.b32 %r12, %r7, 2;")
    e("    ld.param.u32 %r19, [nkgroup]; rem.u32 %r21, %r8, %r19;")
    e("    mul.lo.u32 %r13, %r8, %r0; add.u32 %r14, %r13, %r11;")
    e("    mul.lo.u32 %r15, %r14, %r0; add.u32 %r16, %r15, %r12;")
    e("    mul.wide.u32 %rd1, %r16, 4; ld.param.u64 %rd0, [s_ptr]; add.s64 %rd2, %rd0, %rd1;")
    e("    mul.lo.u32 %r17, %r21, %r0; add.u32 %r18, %r17, %r12; mul.wide.u32 %rd3, %r18, 4;")
    e("    ld.param.u64 %rd4, [k_ptr]; add.s64 %rd5, %rd4, %rd3;")
    e("    ld.param.u64 %rd6, [q_ptr]; add.s64 %rd7, %rd6, %rd3;")
    e("    mul.wide.u32 %rd8, %r14, 4;")
    e("    ld.param.u64 %rd9, [v_ptr]; add.s64 %rd10, %rd9, %rd8;")
    e("    ld.param.u64 %rd11, [out_ptr]; add.s64 %rd12, %rd11, %rd8;")
    e("    ld.param.u32 %r31, [ntok];")
    e("    ld.param.u64 %rd20, [qstride]; ld.param.u64 %rd21, [dstride]; ld.param.u64 %rd22, [ostride];")
    e("    mul.wide.u32 %rd13, %r8, 4;")
    e("    ld.param.u64 %rd14, [decay_ptr]; add.s64 %rd14, %rd14, %rd13;")
    e("    ld.param.u64 %rd15, [beta_ptr]; add.s64 %rd15, %rd15, %rd13;")
    e(f"    ld.param.f32 %f{fosc}, [oscale];")
    e("    setp.eq.u32 %p0, %r7, 0;")
    e("    mov.u32 %r30, 0;")
    for r in range(R):
        e(f"    ld.global.v4.f32 {{%f{4*r},%f{4*r+1},%f{4*r+2},%f{4*r+3}}}, [%rd2+{r*512}];")
    e("GDN8T:")
    e(f"    ld.global.f32 %f{fdec}, [%rd14];")
    e(f"    ld.global.f32 %f{fbt}, [%rd15];")
    e(f"    ld.global.v4.f32 {{%f{fv[0]},%f{fv[1]},%f{fv[2]},%f{fv[3]}}}, [%rd10];")
    e(f"    ld.global.v4.f32 {{%f{fv[4]},%f{fv[5]},%f{fv[6]},%f{fv[7]}}}, [%rd10+16];")
    e(f"    ld.global.v4.f32 {{%f{fk},%f{fk+1},%f{fk+2},%f{fk+3}}}, [%rd5];")
    e(f"    ld.global.v4.f32 {{%f{fq},%f{fq+1},%f{fq+2},%f{fq+3}}}, [%rd7];")
    for r in range(R):
        for q in range(4): e(f"    mul.f32 %f{4*r+q}, %f{4*r+q}, %f{fdec};")
        e(f"    mul.f32 %f{fd[r]}, %f{4*r}, %f{fk};")
        for q in range(1, 4): e(f"    fma.rn.f32 %f{fd[r]}, %f{4*r+q}, %f{fk+q}, %f{fd[r]};")
    for r0 in range(0, R, 4): bfly_quad(fd[r0:r0+4], ft[r0:r0+4], [32, 33, 34, 35])
    for r in range(R):
        e(f"    sub.f32 %f{ftmp[r]}, %f{fv[r]}, %f{fd[r]};")
        e(f"    mul.f32 %f{ftmp[r]}, %f{ftmp[r]}, %f{fbt};")
        for q in range(4): e(f"    fma.rn.f32 %f{4*r+q}, %f{fk+q}, %f{ftmp[r]}, %f{4*r+q};")
    for r in range(R):
        e(f"    mul.f32 %f{fd[r]}, %f{4*r}, %f{fq};")
        for q in range(1, 4): e(f"    fma.rn.f32 %f{fd[r]}, %f{4*r+q}, %f{fq+q}, %f{fd[r]};")
    for r0 in range(0, R, 4): bfly_quad(fd[r0:r0+4], ft[r0:r0+4], [32, 33, 34, 35])
    for r in range(R): e(f"    mul.f32 %f{fd[r]}, %f{fd[r]}, %f{fosc};")
    e(f"    @%p0 st.global.v4.f32 [%rd12], {{%f{fd[0]},%f{fd[1]},%f{fd[2]},%f{fd[3]}}};")
    e(f"    @%p0 st.global.v4.f32 [%rd12+16], {{%f{fd[4]},%f{fd[5]},%f{fd[6]},%f{fd[7]}}};")
    e("    add.s64 %rd5, %rd5, %rd20; add.s64 %rd7, %rd7, %rd20;")
    e("    add.s64 %rd10, %rd10, %rd20; add.s64 %rd12, %rd12, %rd22;")
    e("    add.s64 %rd14, %rd14, %rd21; add.s64 %rd15, %rd15, %rd21;")
    e("    add.u32 %r30, %r30, 1; setp.lt.u32 %p5, %r30, %r31; @%p5 bra GDN8T;")
    for r in range(R):
        e(f"    st.global.v4.f32 [%rd2+{r*512}], {{%f{4*r},%f{4*r+1},%f{4*r+2},%f{4*r+3}}};")
    e("    ret;")
    e("}")
    e("")


# ------------------------------------ gdn_prep_b (prefill, 8 tok/block) -----
# Loads wa and wb ONCE with ld.global.v4.f32 and dots against up to 8 tokens
# simultaneously, cutting redundant weight reads by 8x on prefill.
def _emit_gdn_prep_b():
    B = 8
    e(".visible .entry gdn_prep_b(")
    e("    .param .u64 wa, .param .u64 wb, .param .u64 x, .param .u64 dt, .param .u64 sa,")
    e("    .param .u64 decay, .param .u64 bt, .param .u32 m, .param .u32 k,")
    e("    .param .u32 ntok, .param .u64 xstride, .param .u64 dstride)")
    e("{")
    e("    .reg .u32 %r<48>; .reg .u64 %rd<24>; .reg .f32 %f<48>; .reg .pred %p<6>;")
    e("    ld.param.u32 %r0, [k]; ld.param.u32 %r30, [ntok];")
    e("    mov.u32 %r1, %tid.x; mov.u32 %r2, %ctaid.x; mov.u32 %r26, %ctaid.y;")
    e(f"    shl.b32 %r27, %r26, 3;")   # t0 = ctaid.y * 8
    e("    ld.param.u64 %rd0, [wa]; ld.param.u64 %rd1, [wb]; ld.param.u64 %rd2, [x];")
    e("    ld.param.u64 %rd16, [xstride]; ld.param.u64 %rd18, [dstride];")
    e("    mul.lo.u32 %r3, %r2, %r0;")
    e("    mul.wide.u32 %rd8, %r3, 4; add.s64 %rd0, %rd0, %rd8; add.s64 %rd1, %rd1, %rd8;")
    e("    cvt.u64.u32 %rd17, %r27; mul.lo.s64 %rd17, %rd17, %rd16; add.s64 %rd2, %rd2, %rd17;")
    # sub.s32 nt = min(8, ntok - t0)
    e("    sub.s32 %r28, %r30, %r27; min.s32 %r28, %r28, 8;")
    for b in range(B):
        e(f"    mov.f32 %f{b}, 0f00000000; mov.f32 %f{8+b}, 0f00000000;")
    e("    shl.b32 %r5, %r1, 2;")   # k index step = 32*4 = 128 floats
    e("GPBL:")
    e("    setp.ge.u32 %p0, %r5, %r0; @%p0 bra GPBD;")
    e("    mul.wide.u32 %rd6, %r5, 4;")
    e("    add.s64 %rd9, %rd0, %rd6; add.s64 %rd10, %rd1, %rd6;")
    e("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd9];")
    e("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd10];")
    e("    add.s64 %rd7, %rd2, %rd6;")
    for b in range(B):
        e(f"    setp.lt.s32 %p1, {b}, %r28; @!%p1 bra GPBSK{b};")
        e("    ld.global.v4.f32 {%f24,%f25,%f26,%f27}, [%rd7];")
        for q in range(4):
            e(f"    fma.rn.f32 %f{b}, %f{24+q}, %f{16+q}, %f{b};")
            e(f"    fma.rn.f32 %f{8+b}, %f{24+q}, %f{20+q}, %f{8+b};")
        e(f"    add.s64 %rd7, %rd7, %rd16;")
        e(f"GPBSK{b}:")
    e("    add.u32 %r5, %r5, 128; bra GPBL;")
    e("GPBD:")
    for b in range(B):
        bfly(b, 30, 32, 33)
        bfly(8 + b, 30, 32, 33)
    e("    setp.eq.u32 %p1, %r1, 0; @!%p1 bra GPBE;")
    e("    mul.wide.u32 %rd11, %r2, 4;")
    e("    ld.param.u64 %rd12, [dt]; add.s64 %rd12, %rd12, %rd11; ld.global.f32 %f32, [%rd12];")
    e("    ld.param.u64 %rd13, [sa]; add.s64 %rd13, %rd13, %rd11; ld.global.f32 %f33, [%rd13];")
    e("    ld.param.u64 %rd14, [decay]; add.s64 %rd14, %rd14, %rd11;")
    e("    ld.param.u64 %rd15, [bt]; add.s64 %rd15, %rd15, %rd11;")
    e("    cvt.u64.u32 %rd19, %r27; mul.lo.s64 %rd19, %rd19, %rd18;")
    e("    add.s64 %rd14, %rd14, %rd19; add.s64 %rd15, %rd15, %rd19;")
    for b in range(B):
        e(f"    setp.lt.s32 %p2, {b}, %r28; @!%p2 bra GPBW{b};")
        e(f"    add.f32 %f34, %f32, %f{b}; mov.f32 %f35, %f34;")
        e(f"    setp.gt.f32 %p3, %f34, 0f41A00000; @%p3 bra GPBS{b};")
        e("    mul.f32 %f36, %f34, 0f3FB8AA3B; ex2.approx.f32 %f36, %f36;")
        e("    add.f32 %f36, %f36, 0f3F800000; lg2.approx.f32 %f36, %f36;")
        e("    mul.f32 %f35, %f36, 0f3F317218;")
        e(f"GPBS{b}:")
        e("    mul.f32 %f35, %f35, %f33; mul.f32 %f35, %f35, 0f3FB8AA3B; ex2.approx.f32 %f35, %f35;")
        e("    st.global.f32 [%rd14], %f35;")
        e(f"    neg.f32 %f37, %f{8+b}; mul.f32 %f37, %f37, 0f3FB8AA3B; ex2.approx.f32 %f37, %f37;")
        e("    add.f32 %f37, %f37, 0f3F800000; div.rn.f32 %f37, 0f3F800000, %f37;")
        e("    st.global.f32 [%rd15], %f37;")
        e("    add.s64 %rd14, %rd14, %rd18; add.s64 %rd15, %rd15, %rd18;")
        e(f"GPBW{b}:")
    e("GPBE:")
    e("    ret;")
    e("}")
    e("")


_emit_gdn_r8()
_emit_gdn_prep_b()

with open(OUT, "w") as f:
    f.write("\n".join(L) + "\n")
print(f"wrote {OUT}  ({len(L)} lines)")
