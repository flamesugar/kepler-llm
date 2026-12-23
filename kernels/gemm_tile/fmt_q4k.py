"""Q4_K stage: 16 packed bytes per 32 weights, with a packed (scale, min) u32
per 32-value chunk.  Uses pure-LOP zero-I2F magic-bias unpacking split across
lo/hi BK_S=16 SMEM phases.
"""

from .ptx import decode_half

NAME = "q4k"
HAS_MIN = True


def emit_global(e):
    # q_ptr + (row*nb + chunk)*16 + group*4
    e("    shl.b32 %r30, %r11, 4;")
    e("    add.u32 %r30, %r30, %r37;")
    e("    cvt.u64.u32 %rd5, %r30;")
    e("    add.s64 %rd5, %rd1, %rd5;")
    e("    ld.global.u32 %r31, [%rd5];")
    # gpu_upload packs (scale, min) into one u32 per 32-value chunk
    e("    shl.b32 %r32, %r11, 2;")
    e("    cvt.u64.u32 %rd6, %r32;")
    e("    add.s64 %rd6, %rd2, %rd6;")
    e("    ld.global.u32 %r33, [%rd6];")


def emit_store_lo(e):
    e("    and.b32 %r34, %r33, 0xffff;")
    decode_half(e, "%r34", "%f52", {"h": "%h0"})   # scale
    e("    shr.u32 %r34, %r33, 16;")
    decode_half(e, "%r34", "%f53", {"h": "%h1"})   # min
    e("    fma.rn.f32 %f53, %f52, 0fCB000000, %f53;")  # min - 8388608.0f * scale
    for i in range(4):
        if i == 0:
            e("    and.b32 %r35, %r31, 0xf;")
        else:
            e(f"    shr.u32 %r35, %r31, {8 * i};")
            e("    and.b32 %r35, %r35, 0xf;")
        e("    or.b32 %r35, %r35, 0x4b000000;")
        e(f"    mov.b32 %f{40 + i}, %r35;")
        e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f52, %f53;")
    e("    st.shared.v4.f32 [%r36], {%f40, %f41, %f42, %f43};")


def emit_store_hi(e):
    for i in range(4):
        e(f"    shr.u32 %r35, %r31, {8 * i + 4};")
        e("    and.b32 %r35, %r35, 0xf;")
        e("    or.b32 %r35, %r35, 0x4b000000;")
        e(f"    mov.b32 %f{40 + i}, %r35;")
        e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f52, %f53;")
    e("    st.shared.v4.f32 [%r36], {%f40, %f41, %f42, %f43};")


def emit_stage(e):
    emit_global(e)
    emit_store_lo(e)
    emit_store_hi(e)
