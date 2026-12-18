"""Paged-attention decode kernel (f32 K/V in reference-counted pages).

Emitted into ops.ptx. One warp per (sequence, query head); K/V live in page
blocks addressed through per-sequence page tables, so several sequences with
different page layouts run in one launch (grid = B * nhead). Query layout is the
same [q | gate] pair per head as attn_decode; scores scratch is [B][nhead][max_t].
Only the f32 KV path is implemented here; the CPU reference is
paged_attention_cpu() in src/paged_attn.c.
"""


def emit():
    L = []
    e = L.append
    e(".shared .align 4 .b32 ap_inv;")
    e(".shared .align 4 .b32 apq_inv;")
    e(".visible .entry attn_paged_f32(")
    for p in ("q_ptr", "kblocks", "vblocks", "ktable", "vtable", "out_ptr",
              "scores_ptr", "qpos_ptr", "kpage_stride", "vpage_stride",
              "row_stride"):
        e(f"    .param .u64 {p},")
    for p in ("B", "max_blocks", "max_t", "hd", "nkv", "rep", "nhead",
              "bpb", "gate_type"):
        e(f"    .param .u32 {p},")
    e("    .param .f32 scale")
    e(")")
    e("{")
    e("    .reg .pred %p<16>;")
    e("    .reg .u32 %r<64>;")
    e("    .reg .u64 %rd<48>;")
    e("    .reg .f32 %f<48>;")
    # Parameters
    e("    ld.param.u64 %rd0, [q_ptr];")
    e("    ld.param.u64 %rd1, [kblocks];")
    e("    ld.param.u64 %rd2, [vblocks];")
    e("    ld.param.u64 %rd3, [ktable];")
    e("    ld.param.u64 %rd4, [vtable];")
    e("    ld.param.u64 %rd5, [out_ptr];")
    e("    ld.param.u64 %rd6, [scores_ptr];")
    e("    ld.param.u64 %rd7, [qpos_ptr];")
    e("    ld.param.u64 %rd20, [kpage_stride];")
    e("    ld.param.u64 %rd21, [vpage_stride];")
    e("    ld.param.u64 %rd22, [row_stride];")
    e("    ld.param.f32 %f20, [scale];")
    e("    ld.param.u32 %r0, [hd];")
    e("    ld.param.u32 %r2, [rep];")
    e("    ld.param.u32 %r3, [nhead];")
    e("    ld.param.u32 %r4, [bpb];")
    e("    ld.param.u32 %r5, [max_t];")
    e("    ld.param.u32 %r6, [max_blocks];")
    e("    ld.param.u32 %r7, [gate_type];")

    e("    mov.u32 %r10, %tid.x;")
    e("    mov.u32 %r11, %ctaid.x;")
    e("    div.u32 %r12, %r11, %r3;")        # b
    e("    rem.u32 %r13, %r11, %r3;")        # h
    e("    div.u32 %r14, %r13, %r2;")        # kvh
    # lim = qpos[b] + 1
    e("    mul.wide.u32 %rd8, %r12, 4;")
    e("    add.s64 %rd8, %rd7, %rd8;")
    e("    ld.global.u32 %r15, [%rd8];")
    e("    add.u32 %r15, %r15, 1;")

    # Per-head bases: q [B][nhead][2*hd], gate follows q at +hd.
    e("    mul.lo.u32 %r16, %r12, %r3;")
    e("    add.u32 %r16, %r16, %r13;")      # bh = b*nhead + h
    e("    shl.b32 %r17, %r0, 1;")
    e("    mul.lo.u32 %r18, %r16, %r17;")
    e("    mul.wide.u32 %rd9, %r18, 4;")
    e("    add.s64 %rd9, %rd0, %rd9;")      # q head base
    e("    mul.wide.u32 %rd10, %r0, 4;")
    e("    add.s64 %rd11, %rd9, %rd10;")    # gate head base
    e("    mul.lo.u32 %r19, %r16, %r5;")    # bh * max_t
    e("    mul.wide.u32 %rd12, %r19, 4;")
    e("    add.s64 %rd12, %rd6, %rd12;")    # score row base
    e("    mul.lo.u32 %r18, %r16, %r0;")
    e("    mul.wide.u32 %rd13, %r18, 4;")
    e("    add.s64 %rd25, %rd5, %rd13;")    # out head base

    # ---- pass 1: scores --------------------------------------------------
    e("    mov.u32 %r21, 0;")
    e("AP1:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra AP1D;")
    e("    div.u32 %r24, %r21, %r4;")
    e("    rem.u32 %r25, %r21, %r4;")
    e("    mul.lo.u32 %r26, %r12, %r6;")
    e("    add.u32 %r26, %r26, %r24;")
    e("    mul.wide.u32 %rd14, %r26, 4;")
    e("    add.s64 %rd14, %rd3, %rd14;")
    e("    ld.global.u32 %r27, [%rd14];")
    e("    cvt.u64.u32 %rd15, %r27;")
    e("    mul.lo.u64 %rd15, %rd15, %rd20;")
    e("    add.s64 %rd14, %rd1, %rd15;")
    e("    cvt.u64.u32 %rd16, %r25;")
    e("    mul.lo.u64 %rd16, %rd16, %rd22;")
    e("    add.s64 %rd14, %rd14, %rd16;")
    e("    mul.lo.u32 %r28, %r14, %r0;")
    e("    mul.wide.u32 %rd17, %r28, 4;")
    e("    add.s64 %rd14, %rd14, %rd17;")
    e("    mov.f32 %f0, 0f00000000;")
    e("    mov.u32 %r22, %r10;")
    e("AP1K:")
    e("    setp.ge.u32 %p2, %r22, %r0;")
    e("    @%p2 bra AP1KD;")
    e("    mul.wide.u32 %rd18, %r22, 4;")
    e("    add.s64 %rd19, %rd9, %rd18;")
    e("    ld.global.f32 %f1, [%rd19];")
    e("    add.s64 %rd19, %rd14, %rd18;")
    e("    ld.global.f32 %f2, [%rd19];")
    e("    fma.rn.f32 %f0, %f1, %f2, %f0;")
    e("    add.u32 %r22, %r22, 32;")
    e("    bra AP1K;")
    e("AP1KD:")
    for off in (16, 8, 4, 2, 1):
        e("    mov.b32 %r30, %f0;")
        e(f"    shfl.sync.bfly.b32 %r31, %r30, {off}, 0x1f, 0xffffffff;")
        e("    mov.b32 %f3, %r31;")
        e("    add.f32 %f0, %f0, %f3;")
    e("    setp.ne.u32 %p3, %r10, 0;")
    e("    @%p3 bra AP1S;")
    e("    mul.f32 %f0, %f0, %f20;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    st.global.f32 [%rd19], %f0;")
    e("AP1S:")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra AP1;")
    e("AP1D:")

    # ---- pass 2: softmax in lane 0 --------------------------------------
    e("    setp.ne.u32 %p3, %r10, 0;")
    e("    @%p3 bra AP2W;")
    e("    mov.f32 %f4, 0fFF800000;")
    e("    mov.u32 %r21, 0;")
    e("AP2M:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra AP2MD;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    ld.global.f32 %f5, [%rd19];")
    e("    max.f32 %f4, %f4, %f5;")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra AP2M;")
    e("AP2MD:")
    e("    mov.f32 %f6, 0f00000000;")
    e("    mov.u32 %r21, 0;")
    e("AP2E:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra AP2ED;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    ld.global.f32 %f5, [%rd19];")
    e("    sub.f32 %f5, %f5, %f4;")
    e("    mul.f32 %f5, %f5, 0f3FB8AA3B;")
    e("    ex2.approx.f32 %f5, %f5;")
    e("    st.global.f32 [%rd19], %f5;")
    e("    add.f32 %f6, %f6, %f5;")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra AP2E;")
    e("AP2ED:")
    e("    div.rn.f32 %f7, 0f3F800000, %f6;")
    e("    st.shared.f32 [ap_inv], %f7;")
    e("AP2W:")
    e("    bar.sync 0;")
    e("    ld.shared.f32 %f7, [ap_inv];")

    # ---- pass 3: V accumulation + gate ----------------------------------
    for j in range(8):
        e(f"    mov.f32 %f{10 + j}, 0f00000000;")
    e("    mov.u32 %r21, 0;")
    e("AP3:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra AP3D;")
    e("    div.u32 %r24, %r21, %r4;")
    e("    rem.u32 %r25, %r21, %r4;")
    e("    mul.lo.u32 %r26, %r12, %r6;")
    e("    add.u32 %r26, %r26, %r24;")
    e("    mul.wide.u32 %rd14, %r26, 4;")
    e("    add.s64 %rd14, %rd4, %rd14;")
    e("    ld.global.u32 %r27, [%rd14];")
    e("    cvt.u64.u32 %rd15, %r27;")
    e("    mul.lo.u64 %rd15, %rd15, %rd21;")
    e("    add.s64 %rd14, %rd2, %rd15;")
    e("    cvt.u64.u32 %rd16, %r25;")
    e("    mul.lo.u64 %rd16, %rd16, %rd22;")
    e("    add.s64 %rd14, %rd14, %rd16;")
    e("    mul.lo.u32 %r28, %r14, %r0;")
    e("    mul.wide.u32 %rd17, %r28, 4;")
    e("    add.s64 %rd14, %rd14, %rd17;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    ld.global.f32 %f8, [%rd19];")
    for j in range(8):
        e(f"    add.u32 %r23, %r10, {32 * j};")
        e("    setp.lt.u32 %p5, %r23, %r0;")
        e(f"    @!%p5 bra AP3S{j};")
        e("    mul.wide.u32 %rd18, %r23, 4;")
        e("    add.s64 %rd19, %rd14, %rd18;")
        e("    ld.global.f32 %f9, [%rd19];")
        e(f"    fma.rn.f32 %f{10 + j}, %f8, %f9, %f{10 + j};")
        e(f"AP3S{j}:")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra AP3;")
    e("AP3D:")

    # ---- store: out = V * inv * gate_act(gate) ---------------------------
    for j in range(8):
        e(f"    add.u32 %r23, %r10, {32 * j};")
        e("    setp.lt.u32 %p5, %r23, %r0;")
        e(f"    @!%p5 bra AP4S{j};")
        e("    mul.wide.u32 %rd18, %r23, 4;")
        e("    add.s64 %rd19, %rd11, %rd18;")
        e("    ld.global.f32 %f32, [%rd19];")
        e("    neg.f32 %f33, %f32;")
        e("    mul.f32 %f33, %f33, 0f3FB8AA3B;")
        e("    ex2.approx.f32 %f33, %f33;")
        e("    add.f32 %f33, %f33, 0f3F800000;")
        e("    div.rn.f32 %f34, 0f3F800000, %f33;")
        e("    setp.eq.u32 %p6, %r7, 1;")
        e("    @%p6 mul.f32 %f34, %f32, %f34;")
        e("    mul.f32 %f34, %f34, %f7;")
        e(f"    mul.f32 %f35, %f{10 + j}, %f34;")
        e("    add.s64 %rd19, %rd25, %rd18;")
        e("    st.global.f32 [%rd19], %f35;")
        e(f"AP4S{j}:")
    e("    ret;")
    e("}")
    e("")
    _emit_q8(e)
    return L


def _emit_q8(e):
    """Paged attention over packed q8 KV pages.

    Each token row of a K or V page starts with `nkv` f32 scales (one per KV
    head) followed by `nkv * hd` signed int8 values; row_stride is the byte
    distance between tokens inside a page (>= nkv*(4+hd), padded to 4 bytes).
    """
    e(".visible .entry attn_paged_q8(")
    for p in ("q_ptr", "kblocks", "vblocks", "ktable", "vtable", "out_ptr",
              "scores_ptr", "qpos_ptr", "kpage_stride", "vpage_stride",
              "row_stride"):
        e(f"    .param .u64 {p},")
    for p in ("B", "max_blocks", "max_t", "hd", "nkv", "rep", "nhead",
              "bpb", "gate_type"):
        e(f"    .param .u32 {p},")
    e("    .param .f32 scale")
    e(")")
    e("{")
    e("    .reg .pred %p<16>;")
    e("    .reg .u32 %r<64>;")
    e("    .reg .u64 %rd<48>;")
    e("    .reg .f32 %f<48>;")
    e("    .reg .s32 %s<8>;")
    e("    ld.param.u64 %rd0, [q_ptr];")
    e("    ld.param.u64 %rd1, [kblocks];")
    e("    ld.param.u64 %rd2, [vblocks];")
    e("    ld.param.u64 %rd3, [ktable];")
    e("    ld.param.u64 %rd4, [vtable];")
    e("    ld.param.u64 %rd5, [out_ptr];")
    e("    ld.param.u64 %rd6, [scores_ptr];")
    e("    ld.param.u64 %rd7, [qpos_ptr];")
    e("    ld.param.u64 %rd20, [kpage_stride];")
    e("    ld.param.u64 %rd21, [vpage_stride];")
    e("    ld.param.u64 %rd22, [row_stride];")
    e("    ld.param.f32 %f20, [scale];")
    e("    ld.param.u32 %r0, [hd];")
    e("    ld.param.u32 %r2, [rep];")
    e("    ld.param.u32 %r3, [nhead];")
    e("    ld.param.u32 %r4, [bpb];")
    e("    ld.param.u32 %r5, [max_t];")
    e("    ld.param.u32 %r6, [max_blocks];")
    e("    ld.param.u32 %r7, [gate_type];")
    e("    ld.param.u32 %r8, [nkv];")
    e("    shl.b32 %r20, %r8, 2;")        # nkv*4 bytes of scales per row

    e("    mov.u32 %r10, %tid.x;")
    e("    mov.u32 %r11, %ctaid.x;")
    e("    div.u32 %r12, %r11, %r3;")        # b
    e("    rem.u32 %r13, %r11, %r3;")        # h
    e("    div.u32 %r14, %r13, %r2;")        # kvh
    e("    mul.wide.u32 %rd8, %r12, 4;")
    e("    add.s64 %rd8, %rd7, %rd8;")
    e("    ld.global.u32 %r15, [%rd8];")
    e("    add.u32 %r15, %r15, 1;")           # lim = qpos[b] + 1

    e("    mul.lo.u32 %r16, %r12, %r3;")
    e("    add.u32 %r16, %r16, %r13;")        # bh = b*nhead + h
    e("    shl.b32 %r17, %r0, 1;")
    e("    mul.lo.u32 %r18, %r16, %r17;")
    e("    mul.wide.u32 %rd9, %r18, 4;")
    e("    add.s64 %rd9, %rd0, %rd9;")        # q head base [B][nhead][2*hd]
    e("    mul.wide.u32 %rd10, %r0, 4;")
    e("    add.s64 %rd11, %rd9, %rd10;")      # gate head base
    e("    mul.lo.u32 %r19, %r16, %r5;")      # bh * max_t
    e("    mul.wide.u32 %rd12, %r19, 4;")
    e("    add.s64 %rd12, %rd6, %rd12;")      # score row base
    e("    mul.lo.u32 %r18, %r16, %r0;")
    e("    mul.wide.u32 %rd13, %r18, 4;")
    e("    add.s64 %rd25, %rd5, %rd13;")      # out head base

    # ---- pass 1: scores (q8 K: int8 * per-row scale) ---------------------
    e("    mov.u32 %r21, 0;")
    e("APQ1:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra APQ1D;")
    e("    div.u32 %r24, %r21, %r4;")
    e("    rem.u32 %r25, %r21, %r4;")
    e("    mul.lo.u32 %r26, %r12, %r6;")
    e("    add.u32 %r26, %r26, %r24;")
    e("    mul.wide.u32 %rd14, %r26, 4;")
    e("    add.s64 %rd14, %rd3, %rd14;")
    e("    ld.global.u32 %r27, [%rd14];")
    e("    cvt.u64.u32 %rd15, %r27;")
    e("    mul.lo.u64 %rd15, %rd15, %rd20;")
    e("    add.s64 %rd14, %rd1, %rd15;")
    e("    cvt.u64.u32 %rd16, %r25;")
    e("    mul.lo.u64 %rd16, %rd16, %rd22;")
    e("    add.s64 %rd14, %rd14, %rd16;")      # page + row base
    e("    mul.lo.u32 %r28, %r14, 4;")
    e("    cvt.u64.u32 %rd17, %r28;")
    e("    add.s64 %rd17, %rd14, %rd17;")
    e("    ld.global.f32 %f18, [%rd17];")     # K scale for this kv head
    e("    mul.lo.u32 %r28, %r14, %r0;")
    e("    add.u32 %r28, %r28, %r20;")        # nkv*4 + kvh*hd
    e("    cvt.u64.u32 %rd17, %r28;")
    e("    add.s64 %rd14, %rd14, %rd17;")      # K data row base
    e("    mov.f32 %f0, 0f00000000;")
    e("    mov.u32 %r22, %r10;")
    e("APQ1K:")
    e("    setp.ge.u32 %p2, %r22, %r0;")
    e("    @%p2 bra APQ1KD;")
    e("    mul.wide.u32 %rd18, %r22, 4;")
    e("    add.s64 %rd19, %rd9, %rd18;")
    e("    ld.global.f32 %f1, [%rd19];")
    e("    cvt.u64.u32 %rd24, %r22;")
    e("    add.s64 %rd19, %rd14, %rd24;")
    e("    ld.global.s8 %s1, [%rd19];")
    e("    cvt.rn.f32.s32 %f2, %s1;")
    e("    fma.rn.f32 %f0, %f1, %f2, %f0;")
    e("    add.u32 %r22, %r22, 32;")
    e("    bra APQ1K;")
    e("APQ1KD:")
    for off in (16, 8, 4, 2, 1):
        e("    mov.b32 %r30, %f0;")
        e(f"    shfl.sync.bfly.b32 %r31, %r30, {off}, 0x1f, 0xffffffff;")
        e("    mov.b32 %f3, %r31;")
        e("    add.f32 %f0, %f0, %f3;")
    e("    setp.ne.u32 %p3, %r10, 0;")
    e("    @%p3 bra APQ1S;")
    e("    mul.f32 %f0, %f0, %f18;")
    e("    mul.f32 %f0, %f0, %f20;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    st.global.f32 [%rd19], %f0;")
    e("APQ1S:")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra APQ1;")
    e("APQ1D:")

    # ---- pass 2: softmax in lane 0 --------------------------------------
    e("    setp.ne.u32 %p3, %r10, 0;")
    e("    @%p3 bra APQ2W;")
    e("    mov.f32 %f4, 0fFF800000;")
    e("    mov.u32 %r21, 0;")
    e("APQ2M:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra APQ2MD;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    ld.global.f32 %f5, [%rd19];")
    e("    max.f32 %f4, %f4, %f5;")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra APQ2M;")
    e("APQ2MD:")
    e("    mov.f32 %f6, 0f00000000;")
    e("    mov.u32 %r21, 0;")
    e("APQ2E:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra APQ2ED;")
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    ld.global.f32 %f5, [%rd19];")
    e("    sub.f32 %f5, %f5, %f4;")
    e("    mul.f32 %f5, %f5, 0f3FB8AA3B;")
    e("    ex2.approx.f32 %f5, %f5;")
    e("    st.global.f32 [%rd19], %f5;")
    e("    add.f32 %f6, %f6, %f5;")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra APQ2E;")
    e("APQ2ED:")
    e("    div.rn.f32 %f7, 0f3F800000, %f6;")
    e("    st.shared.f32 [apq_inv], %f7;")
    e("APQ2W:")
    e("    bar.sync 0;")
    e("    ld.shared.f32 %f7, [apq_inv];")

    # ---- pass 3: V accumulation (q8 V: int8 * per-row scale) ------------
    for j in range(8):
        e(f"    mov.f32 %f{10 + j}, 0f00000000;")
    e("    mov.u32 %r21, 0;")
    e("APQ3:")
    e("    setp.ge.u32 %p1, %r21, %r15;")
    e("    @%p1 bra APQ3D;")
    e("    div.u32 %r24, %r21, %r4;")
    e("    rem.u32 %r25, %r21, %r4;")
    e("    mul.lo.u32 %r26, %r12, %r6;")
    e("    add.u32 %r26, %r26, %r24;")
    e("    mul.wide.u32 %rd14, %r26, 4;")
    e("    add.s64 %rd14, %rd4, %rd14;")
    e("    ld.global.u32 %r27, [%rd14];")
    e("    cvt.u64.u32 %rd15, %r27;")
    e("    mul.lo.u64 %rd15, %rd15, %rd21;")
    e("    add.s64 %rd14, %rd2, %rd15;")
    e("    cvt.u64.u32 %rd16, %r25;")
    e("    mul.lo.u64 %rd16, %rd16, %rd22;")
    e("    add.s64 %rd14, %rd14, %rd16;")      # page + row base
    e("    mul.lo.u32 %r28, %r14, 4;")
    e("    cvt.u64.u32 %rd17, %r28;")
    e("    add.s64 %rd17, %rd14, %rd17;")
    e("    ld.global.f32 %f19, [%rd17];")     # V scale for this kv head
    e("    mul.lo.u32 %r28, %r14, %r0;")
    e("    add.u32 %r28, %r28, %r20;")
    e("    cvt.u64.u32 %rd17, %r28;")
    e("    add.s64 %rd14, %rd14, %rd17;")      # V data row base
    e("    mul.wide.u32 %rd18, %r21, 4;")
    e("    add.s64 %rd19, %rd12, %rd18;")
    e("    ld.global.f32 %f8, [%rd19];")
    e("    mul.f32 %f8, %f8, %f19;")           # softmax weight * V scale
    for j in range(8):
        e(f"    add.u32 %r23, %r10, {32 * j};")
        e("    setp.lt.u32 %p5, %r23, %r0;")
        e(f"    @!%p5 bra APQ3S{j};")
        e("    cvt.u64.u32 %rd18, %r23;")
        e("    add.s64 %rd19, %rd14, %rd18;")
        e("    ld.global.s8 %s1, [%rd19];")
        e("    cvt.rn.f32.s32 %f9, %s1;")
        e(f"    fma.rn.f32 %f{10 + j}, %f8, %f9, %f{10 + j};")
        e(f"APQ3S{j}:")
    e("    add.u32 %r21, %r21, 1;")
    e("    bra APQ3;")
    e("APQ3D:")

    # ---- store: out = V * inv * gate_act(gate) ---------------------------
    for j in range(8):
        e(f"    add.u32 %r23, %r10, {32 * j};")
        e("    setp.lt.u32 %p5, %r23, %r0;")
        e(f"    @!%p5 bra APQ4S{j};")
        e("    mul.wide.u32 %rd18, %r23, 4;")
        e("    add.s64 %rd19, %rd11, %rd18;")
        e("    ld.global.f32 %f32, [%rd19];")
        e("    neg.f32 %f33, %f32;")
        e("    mul.f32 %f33, %f33, 0f3FB8AA3B;")
        e("    ex2.approx.f32 %f33, %f33;")
        e("    add.f32 %f33, %f33, 0f3F800000;")
        e("    div.rn.f32 %f34, 0f3F800000, %f33;")
        e("    setp.eq.u32 %p6, %r7, 1;")
        e("    @%p6 mul.f32 %f34, %f32, %f34;")
        e("    mul.f32 %f34, %f34, %f7;")
        e(f"    mul.f32 %f35, %f{10 + j}, %f34;")
        e("    add.s64 %rd19, %rd25, %rd18;")
        e("    st.global.f32 [%rd19], %f35;")
        e(f"APQ4S{j}:")
    e("    ret;")
    e("}")
    e("")
