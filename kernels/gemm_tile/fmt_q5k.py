"""Q5_K stage: one u8 per weight (0..31), 32 bytes per 32-value chunk, and a
packed (scale,min) u32 per chunk.  A thread owns values
8g..8g+7.
"""

from .ptx import decode_half

NAME = "q5k"
HAS_MIN = True


def emit_global(e):
    # q_ptr + (row*nb + chunk)*32 + group*8   (== row*K + chunk*32 + 8g)
    e("    shl.b32 %r30, %r11, 5;")
    e("    add.u32 %r30, %r30, %r37;")
    e("    cvt.u64.u32 %rd5, %r30;")
    e("    add.s64 %rd5, %rd1, %rd5;")
    e("    ld.global.v2.u32 {%r38, %r39}, [%rd5];")
    # gpu_upload packs (scale, min) into one u32 per 32-value chunk
    e("    shl.b32 %r32, %r11, 2;")
    e("    cvt.u64.u32 %rd6, %r32;")
    e("    add.s64 %rd6, %rd2, %rd6;")
    e("    ld.global.u32 %r33, [%rd6];")


def emit_store(e):
    e("    and.b32 %r34, %r33, 0xffff;")
    decode_half(e, "%r34", "%f24", {"h": "%h0"})
    e("    shr.u32 %r34, %r33, 16;")
    decode_half(e, "%r34", "%f25", {"h": "%h1"})
    for half_off, src in [(0, "%r38"), (16, "%r39")]:
        for i in range(4):
            sh = 8 * i
            if sh:
                e(f"    shr.u32 %r35, {src}, {sh};")
            else:
                e(f"    mov.u32 %r35, {src};")
            e("    and.b32 %r35, %r35, 0xff;")
            e(f"    cvt.rn.f32.u32 %f{40 + i}, %r35;")
            e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f24, %f25;")
        e(f"    st.shared.v4.f32 [%r36+{half_off}], {{%f40, %f41, %f42, %f43}};")


def emit_stage(e):
    emit_global(e)
    emit_store(e)
