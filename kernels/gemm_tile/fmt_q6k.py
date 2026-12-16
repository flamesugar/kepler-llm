"""Q6_K stage: one signed byte per weight and an fp16 scale per 16 values.

A thread owns values 8g..8g+7 of the current 32-value chunk, so groups 0..1
use the chunk's first scale and groups 2..3 its second.
"""

from .ptx import decode_half

NAME = "q6k"
HAS_MIN = False


def emit_global(e):
    # q_ptr + (row*nb32 + chunk)*32 + group*8
    e("    shl.b32 %r30, %r11, 5;")
    e("    add.u32 %r30, %r30, %r37;")
    e("    cvt.u64.u32 %rd5, %r30;")
    e("    add.s64 %rd5, %rd1, %rd5;")
    e("    ld.global.v2.u32 {%r38, %r39}, [%rd5];")
    # scale index = row*(2*nb32) + chunk*2 + (group >= 2)
    e("    shl.b32 %r32, %r11, 1;")
    e("    add.u32 %r32, %r32, %r15;")
    e("    shl.b32 %r32, %r32, 1;")
    e("    cvt.u64.u32 %rd6, %r32;")
    e("    add.s64 %rd6, %rd2, %rd6;")
    e("    ld.global.u16 %r34, [%rd6];")


def emit_store(e):
    decode_half(e, "%r34", "%f24", {"h": "%h0"})
    for half_off, src in [(0, "%r38"), (16, "%r39")]:
        for i in range(4):
            sh = 8 * i
            if sh:
                e(f"    shr.u32 %r35, {src}, {sh};")
            else:
                e(f"    mov.u32 %r35, {src};")
            e("    shl.b32 %r35, %r35, 24;")
            e("    shr.s32 %r35, %r35, 24;")
            e(f"    cvt.rn.f32.s32 %f{40 + i}, %r35;")
            e(f"    mul.f32 %f{40 + i}, %f{40 + i}, %f24;")
        e(f"    st.shared.v4.f32 [%r36+{half_off}], {{%f40, %f41, %f42, %f43}};")


def emit_stage(e):
    emit_global(e)
    emit_store(e)
