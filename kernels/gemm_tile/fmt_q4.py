"""Q4_0 stage: 16 packed bytes per 32 weights and one fp16 scale per chunk
(no minimum).  Byte i holds value i in the low nibble and value i+16 in the
high nibble; values are stored biased by 8, so the dequantised value is
scale * (nibble - 8).

Uses pure-LOP zero-I2F magic-bias unpacking (0x4b000000 | nib, fma with scale
and -8388616.0f * scale) split across lo/hi BK_S=16 SMEM phases.
"""

from .ptx import decode_half

NAME = "q4"
HAS_MIN = False


def emit_global(e):
    # q_ptr + (row*nb + chunk)*16 + group*4
    e("    shl.b32 %r30, %r11, 4;")
    e("    add.u32 %r30, %r30, %r37;")
    e("    cvt.u64.u32 %rd5, %r30;")
    e("    add.s64 %rd5, %rd1, %rd5;")
    e("    ld.global.u32 %r31, [%rd5];")
    # scale: fp16 at s_ptr + (row*nb + chunk)*2
    e("    shl.b32 %r32, %r11, 1;")
    e("    cvt.u64.u32 %rd6, %r32;")
    e("    add.s64 %rd6, %rd2, %rd6;")
    e("    ld.global.u16 %r34, [%rd6];")


def emit_store_lo(e):
    decode_half(e, "%r34", "%f52", {"h": "%h0"})
    e("    mul.f32 %f53, %f52, 0fCB000008;")   # -8388616.0f * scale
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
    # %f52 (scale) and %f53 (-8388616.0f * scale) stay live from emit_store_lo.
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
