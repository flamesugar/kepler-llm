"""FlashAttention-style read-out for the q8 KV cache during prefill.

The row kernel (`attn_decode_q8`) gives every head its own warp, so four warps
re-read the same K/V rows of one KV head from global memory.  This kernel
stages a tile of K and V for *both* KV heads in shared memory once and lets
the head warps read it, then folds the softmax into a single online pass
(FlashAttention's running max/sum).

Each block serves two query tokens (QROWS): the eight head warps for each
token share the same staged K/V tile, halving global KV traffic again versus
one token per block.  The block loops to the last token's causal limit, so
earlier-query warps skip the later positions but still hit the same barriers.

Specialised for the geometry this model uses: head_dim 256, n_head 8,
n_kv 2, q8 KV.  Anything else falls back to the row kernel in gpu_attn.c.
"""

HD = 256
T = 16                 # positions per staged tile
HEAD_WARPS = 8
QROWS = 2              # query tokens per block (one warp group each)
WARPS = HEAD_WARPS * QROWS
THREADS = 32 * WARPS
SH_TILE = HD * T       # bytes per (K or V) x kvh
SH_ALL = 4 * SH_TILE   # [K0][K1][V0][V1]
CHUNKS = SH_ALL // 16  # 16-byte cooperative-load chunks
LOG2E = "0f3FB8AA3B"


def _bfly(e, facc, ftmp, rr, rt):
    for off in (16, 8, 4, 2, 1):
        e(f"    mov.b32 %r{rr}, %f{facc};")
        e(f"    shfl.sync.bfly.b32 %r{rt}, %r{rr}, {off}, 0x1f, 0xffffffff;")
        e(f"    mov.b32 %f{ftmp}, %r{rt};")
        e(f"    add.f32 %f{facc}, %f{facc}, %f{ftmp};")


def _unpack4(e, src, fa, fb, fc, fd, ra, rb, rc, rd, sa, sb, sc, sd):
    """signed int8 x4 in u32 `src` -> f32 regs.  Reuses four u32 + four s32."""
    e(f"    and.b32 %r{ra}, %r{src}, 0xff;")
    e(f"    shl.b32 %r{ra}, %r{ra}, 24;")
    e(f"    shr.s32 %s{sa}, %r{ra}, 24;")
    e(f"    cvt.rn.f32.s32 %f{fa}, %s{sa};")
    e(f"    shr.u32 %r{rb}, %r{src}, 8;")
    e(f"    and.b32 %r{rb}, %r{rb}, 0xff;")
    e(f"    shl.b32 %r{rb}, %r{rb}, 24;")
    e(f"    shr.s32 %s{sb}, %r{rb}, 24;")
    e(f"    cvt.rn.f32.s32 %f{fb}, %s{sb};")
    e(f"    shr.u32 %r{rc}, %r{src}, 16;")
    e(f"    and.b32 %r{rc}, %r{rc}, 0xff;")
    e(f"    shl.b32 %r{rc}, %r{rc}, 24;")
    e(f"    shr.s32 %s{sc}, %r{rc}, 24;")
    e(f"    cvt.rn.f32.s32 %f{fc}, %s{sc};")
    e(f"    shr.u32 %r{rd}, %r{src}, 24;")
    e(f"    shl.b32 %r{rd}, %r{rd}, 24;")
    e(f"    shr.s32 %s{sd}, %r{rd}, 24;")
    e(f"    cvt.rn.f32.s32 %f{fd}, %s{sd};")


def _sigmoid4(e, fa, fb, fc, fd, ft):
    """Apply the output gate: sigmoid(f) or swish(f), selected by %psw."""
    for f in (fa, fb, fc, fd):
        e(f"    neg.f32 %f{ft}, %f{f};")
        e(f"    mul.f32 %f{ft}, %f{ft}, {LOG2E};")
        e(f"    ex2.approx.f32 %f{ft}, %f{ft};")
        e(f"    add.f32 %f{ft}, %f{ft}, 0f3F800000;")
        e(f"    selp.f32 %f{f}, %f{f}, 0f3F800000, %psw;")
        e(f"    div.rn.f32 %f{f}, %f{f}, %f{ft};")


def emit():
    L = []
    e = L.append
    e("// ---- FlashAttention-style prefill read-out (q8 KV, hd=256) ---------")
    e(".visible .entry attn_prefill_cache_q8(")
    e("    .param .u64 q_ptr,")
    e("    .param .u64 kc_ptr,")
    e("    .param .u64 ks_ptr,")
    e("    .param .u64 vc_ptr,")
    e("    .param .u64 vs_ptr,")
    e("    .param .u64 out_ptr,")
    e("    .param .u32 pos0,")
    e("    .param .u32 ntok,")
    e("    .param .u32 qstride,")
    e("    .param .u32 ostride,")
    e("    .param .f32 scale,")
    e("    .param .u32 gate_type")
    e(")")
    e("{")
    e(f"    .shared .align 16 .b8 shkv[{SH_ALL}];")
    e("    .reg .u32 %r<48>;")
    e("    .reg .u64 %rd<32>;")
    e("    .reg .f32 %f<48>;")
    e("    .reg .s32 %s<8>;")
    e("    .reg .pred %p<16>;")
    e("    .reg .u32 %gt;")
    e("    .reg .pred %psw;")
    e("    ld.param.u32 %gt, [gate_type];")
    e("    setp.eq.u32 %psw, %gt, 1;")

    # --- identity ---------------------------------------------------------
    e("    ld.param.u32 %r0, [pos0];")
    e("    ld.param.u32 %r44, [ntok];")
    e("    mov.u32 %r1, %ctaid.y;")              # block row
    e(f"    mul.lo.u32 %r1, %r1, {QROWS};")      # block * QROWS
    e(f"    add.u32 %r46, %r1, {QROWS - 1};")     # last query row in block
    e("    sub.u32 %r45, %r44, 1;")              # ntok - 1
    e("    min.u32 %r46, %r46, %r45;")
    e("    add.u32 %r46, %r0, %r46;")            # block's max query pos
    e("    mov.u32 %r2, %tid.x;")
    e("    shr.u32 %r45, %r2, 5;")               # warp 0..15
    e("    and.b32 %r3, %r45, 7;")               # head = warp % 8
    e("    shr.u32 %r45, %r45, 3;")              # qslot = warp / 8
    e("    add.u32 %r1, %r1, %r45;")             # query row in chunk
    e("    setp.lt.u32 %p0, %r1, %r44;")         # valid (tail block may be odd)
    e("    sub.u32 %r45, %r44, 1;")
    e("    min.u32 %r1, %r1, %r45;")             # clamp tail warp to last row
    e("    add.u32 %r4, %r0, %r1;")              # own causal pos
    e("    and.b32 %r5, %r2, 31;")               # lane
    e("    shr.u32 %r6, %r3, 2;")                # kv head (4 heads per kv)
    e("    mov.u32 %r32, shkv;")                 # shared base offset

    # --- pointers ---------------------------------------------------------
    e("    ld.param.u64 %rd0, [q_ptr];")
    e("    ld.param.u32 %r7, [qstride];")
    e("    mul.wide.u32 %rd1, %r1, %r7;")
    e("    add.s64 %rd0, %rd0, %rd1;")            # q row
    e("    mul.lo.u32 %r8, %r3, 2048;")           # head * (2*hd*4)
    e("    mul.wide.u32 %rd2, %r8, 1;")
    e("    add.s64 %rd3, %rd0, %rd2;")            # q[head] ; gate at +1024
    e("    ld.param.u64 %rd4, [kc_ptr];")
    e("    ld.param.u64 %rd7, [vc_ptr];")
    e("    shl.b32 %r9, %r6, 8;")                 # kvh*hd
    e("    mul.wide.u32 %rd5, %r9, 1;")
    e("    add.s64 %rd6, %rd4, %rd5;")            # K rows of this kv head
    e("    add.s64 %rd8, %rd7, %rd5;")            # V rows of this kv head
    e("    ld.param.u64 %rd9, [ks_ptr];")
    e("    ld.param.u64 %rd12, [vs_ptr];")
    e("    mul.wide.u32 %rd13, %r6, 4;")          # kvh * sizeof(float)
    e("    add.s64 %rd10, %rd9, %rd13;")          # &ks[kvh]
    e("    add.s64 %rd11, %rd12, %rd13;")         # &vs[kvh]

    # --- q values are constant across tiles: lane covers d0 and d0+128 ----
    e("    shl.b32 %r10, %r5, 2;")               # d0 = lane*4
    e("    add.u32 %r11, %r10, 128;")             # d1 = d0 + 128
    e("    mul.wide.u32 %rd13, %r10, 4;")
    e("    add.s64 %rd14, %rd3, %rd13;")
    e("    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd14];")
    e("    mul.wide.u32 %rd15, %r11, 4;")
    e("    add.s64 %rd16, %rd3, %rd15;")
    e("    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd16];")

    # --- running softmax state -------------------------------------------
    e("    mov.f32 %f16, 0fFF800000;")            # m
    e("    mov.f32 %f17, 0f00000000;")            # l
    for i in range(8, 16):
        e(f"    mov.f32 %f{i}, 0f00000000;")      # acc
    e("    mov.u32 %r12, 0;")                     # t0

    # --- tile loop --------------------------------------------------------
    e("ATC_TILE:")
    e("    setp.gt.u32 %p1, %r12, %r46;")
    e("    @%p1 bra ATC_DONE;")

    # cooperative 16-byte staging, 1024 chunks / 256 threads
    e("    mov.u32 %r13, %r2;")
    e("ATC_LOAD:")
    e(f"    setp.ge.u32 %p2, %r13, {CHUNKS};")
    e("    @%p2 bra ATC_LOADD;")
    e("    shr.u32 %r33, %r13, 8;")               # array 0..3
    e("    and.b32 %r37, %r13, 255;")
    e("    shr.u32 %r34, %r37, 4;")               # t_local
    e("    and.b32 %r35, %r37, 15;")
    e("    shl.b32 %r35, %r35, 4;")               # d = (within%16)*16
    e("    add.u32 %r36, %r12, %r34;")            # row
    e("    min.u32 %r36, %r36, %r46;")            # clamp to block's last pos
    e("    and.b32 %r38, %r33, 1;")               # kvh of this array
    e("    shl.b32 %r38, %r38, 8;")
    e("    mul.wide.u32 %rd17, %r38, 1;")
    e("    add.s64 %rd18, %rd4, %rd17;")          # K base for that kvh
    e("    add.s64 %rd19, %rd7, %rd17;")          # V base for that kvh
    e("    setp.ge.u32 %p3, %r33, 2;")
    e("    selp.b64 %rd20, %rd19, %rd18, %p3;")
    e("    mul.lo.u32 %r39, %r36, 512;")          # row * nkv*hd
    e("    add.u32 %r39, %r39, %r35;")
    e("    mul.wide.u32 %rd21, %r39, 1;")
    e("    add.s64 %rd20, %rd20, %rd21;")
    e("    ld.global.v4.u32 {%r40, %r41, %r42, %r43}, [%rd20];")
    e("    shl.b32 %r33, %r33, 12;")              # array * 4096
    e("    shl.b32 %r34, %r34, 8;")               # t_local * 256
    e("    add.u32 %r33, %r33, %r34;")
    e("    add.u32 %r33, %r33, %r35;")
    e("    add.u32 %r33, %r33, %r32;")
    e("    st.shared.v4.u32 [%r33], {%r40, %r41, %r42, %r43};")
    e(f"    add.u32 %r13, %r13, {THREADS};")
    e("    bra ATC_LOAD;")
    e("ATC_LOADD:")
    e("    bar.sync 0;")

    # t_end = min(t0+T, pos_end+1) so every warp hits the same barriers;
    # warps whose own query is earlier skip the extra positions below.
    e(f"    add.u32 %r14, %r12, {T};")
    e("    add.u32 %r15, %r46, 1;")
    e("    min.u32 %r14, %r14, %r15;")
    e("    mov.u32 %r16, %r12;")

    e("ATC_T:")
    e("    setp.ge.u32 %p4, %r16, %r14;")
    e("    @%p4 bra ATC_TD;")
    e("    setp.gt.u32 %p6, %r16, %r4;")
    e("    @%p6 bra ATC_TNEXT;")
    e("    sub.u32 %r17, %r16, %r12;")            # t_local
    e("    shl.b32 %r18, %r6, 12;")               # kvh*4096
    e("    shl.b32 %r19, %r17, 8;")               # t_local*256
    e("    add.u32 %r20, %r18, %r19;")

    # dot(q, K[t]) over 8 values per lane
    e("    add.u32 %r21, %r20, %r10;")
    e("    add.u32 %r22, %r32, %r21;")
    e("    ld.shared.u32 %r23, [%r22];")
    _unpack4(e, 23, 18, 19, 20, 21, 24, 25, 26, 27, 1, 2, 3, 4)
    e("    mul.f32 %f26, %f0, %f18;")
    e("    fma.rn.f32 %f26, %f1, %f19, %f26;")
    e("    fma.rn.f32 %f26, %f2, %f20, %f26;")
    e("    fma.rn.f32 %f26, %f3, %f21, %f26;")
    e("    add.u32 %r21, %r20, %r11;")
    e("    add.u32 %r22, %r32, %r21;")
    e("    ld.shared.u32 %r23, [%r22];")
    _unpack4(e, 23, 18, 19, 20, 21, 24, 25, 26, 27, 1, 2, 3, 4)
    e("    fma.rn.f32 %f26, %f4, %f18, %f26;")
    e("    fma.rn.f32 %f26, %f5, %f19, %f26;")
    e("    fma.rn.f32 %f26, %f6, %f20, %f26;")
    e("    fma.rn.f32 %f26, %f7, %f21, %f26;")
    _bfly(e, 26, 29, 28, 30)

    # score *= kscale[t] * scale
    e("    mul.lo.u32 %r24, %r16, 2;")           # t * nkv; kvh is in rd10/rd11
    e("    mul.wide.u32 %rd22, %r24, 4;")
    e("    add.s64 %rd23, %rd10, %rd22;")
    e("    ld.global.f32 %f27, [%rd23];")
    e("    ld.param.f32 %f28, [scale];")
    e("    mul.f32 %f26, %f26, %f27;")
    e("    mul.f32 %f26, %f26, %f28;")

    # online max: rescale only when the running max grows
    e("    setp.gt.f32 %p5, %f26, %f16;")
    e("    @!%p5 bra ATC_NOMAX;")
    e("    sub.f32 %f29, %f16, %f26;")
    e(f"    mul.f32 %f29, %f29, {LOG2E};")
    e("    ex2.approx.f32 %f29, %f29;")
    for i in range(8, 16):
        e(f"    mul.f32 %f{i}, %f{i}, %f29;")
    e("    mul.f32 %f17, %f17, %f29;")
    e("    mov.f32 %f16, %f26;")
    e("ATC_NOMAX:")

    # e = exp(score - m); l += e; w = e * vscale
    e("    sub.f32 %f29, %f26, %f16;")
    e(f"    mul.f32 %f29, %f29, {LOG2E};")
    e("    ex2.approx.f32 %f29, %f29;")
    e("    add.f32 %f17, %f17, %f29;")
    e("    add.s64 %rd23, %rd11, %rd22;")
    e("    ld.global.f32 %f30, [%rd23];")
    e("    mul.f32 %f29, %f29, %f30;")

    # acc += w * V[t].  %r20 is the K tile offset (kvh*4096 + t*256); V starts
    # one 4096-byte bank later.  Recompute the base for the second half because
    # _unpack4 reuses %r24..%r27.
    e("    add.u32 %r26, %r20, 8192;")
    e("    add.u32 %r26, %r26, %r10;")
    e("    add.u32 %r26, %r32, %r26;")
    e("    ld.shared.u32 %r23, [%r26];")
    _unpack4(e, 23, 31, 32, 33, 34, 24, 25, 26, 27, 1, 2, 3, 4)
    for j in range(4):
        e(f"    fma.rn.f32 %f{8 + j}, %f29, %f{31 + j}, %f{8 + j};")
    e("    add.u32 %r26, %r20, 8192;")
    e("    add.u32 %r26, %r26, %r11;")
    e("    add.u32 %r26, %r32, %r26;")
    e("    ld.shared.u32 %r23, [%r26];")
    _unpack4(e, 23, 31, 32, 33, 34, 24, 25, 26, 27, 1, 2, 3, 4)
    for j in range(4):
        e(f"    fma.rn.f32 %f{12 + j}, %f29, %f{31 + j}, %f{12 + j};")

    e("ATC_TNEXT:")
    e("    add.u32 %r16, %r16, 1;")
    e("    bra ATC_T;")
    e("ATC_TD:")
    e("    bar.sync 0;")
    e(f"    add.u32 %r12, %r12, {T};")
    e("    bra ATC_TILE;")

    # --- finalise ---------------------------------------------------------
    e("ATC_DONE:")
    e("    @!%p0 bra ATC_END;")
    e("    div.rn.f32 %f18, 0f3F800000, %f17;")    # 1/l
    for j in range(8):
        e(f"    mul.f32 %f{8 + j}, %f{8 + j}, %f18;")

    # gate for d0..d0+3 and d1..d1+3
    e("    add.s64 %rd24, %rd3, 1024;")             # + hd*4
    e("    mul.wide.u32 %rd25, %r10, 4;")
    e("    add.s64 %rd26, %rd24, %rd25;")
    e("    ld.global.v4.f32 {%f19, %f20, %f21, %f22}, [%rd26];")
    e("    mul.wide.u32 %rd27, %r11, 4;")
    e("    add.s64 %rd28, %rd24, %rd27;")
    e("    ld.global.v4.f32 {%f23, %f24, %f25, %f26}, [%rd28];")
    _sigmoid4(e, 19, 20, 21, 22, 29)
    _sigmoid4(e, 23, 24, 25, 26, 29)
    for j in range(4):
        e(f"    mul.f32 %f{8 + j}, %f{8 + j}, %f{19 + j};")
        e(f"    mul.f32 %f{12 + j}, %f{12 + j}, %f{23 + j};")

    e("    ld.param.u64 %rd29, [out_ptr];")
    e("    ld.param.u32 %r27, [ostride];")
    e("    mul.wide.u32 %rd30, %r1, %r27;")
    e("    add.s64 %rd29, %rd29, %rd30;")
    e("    shl.b32 %r28, %r3, 10;")                  # head * hd*4
    e("    mul.wide.u32 %rd31, %r28, 1;")
    e("    add.s64 %rd29, %rd29, %rd31;")
    e("    mul.wide.u32 %rd25, %r10, 4;")
    e("    add.s64 %rd26, %rd29, %rd25;")
    e("    st.global.v4.f32 [%rd26], {%f8, %f9, %f10, %f11};")
    e("    mul.wide.u32 %rd27, %r11, 4;")
    e("    add.s64 %rd28, %rd29, %rd27;")
    e("    st.global.v4.f32 [%rd28], {%f12, %f13, %f14, %f15};")
    e("ATC_END:")
    e("    ret;")
    e("}")
    e("")
    return L
