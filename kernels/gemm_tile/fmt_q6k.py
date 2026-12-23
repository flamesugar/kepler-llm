"""Q6_K stage: one signed byte per weight and an fp16 scale per 16 values.

A thread owns values 8g..8g+7 of the current 32-value chunk, so groups 0..1
use the chunk's first scale (and write in the lo BK_S=16 phase) and groups 2..3
use the second scale (and write in the hi BK_S=16 phase).
Uses pure-LOP zero-I2F magic-bias unpacking: xor 0x80 | 0x4b000000 -> bias -8388736.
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


def _emit_unpack(e, pred):
    decode_half(e, "%r34", "%f52", {"h": "%h0"})
    e("    mul.f32 %f53, %f52, 0fCB000080;")   # -(8388608 + 128) * scale
    for half_off, src in [(0, "%r38"), (16, "%r39")]:
        for i in range(4):
            sh = 8 * i
            if sh:
                e(f"    shr.u32 %r35, {src}, {sh};")
                e("    and.b32 %r35, %r35, 0xff;")
            else:
                e(f"    and.b32 %r35, {src}, 0xff;")
            e("    xor.b32 %r35, %r35, 0x80;")
            e("    or.b32 %r35, %r35, 0x4b000000;")
            e(f"    mov.b32 %f{40 + i}, %r35;")
            e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f52, %f53;")
        e(f"    @{pred} st.shared.v4.f32 [%r36+{half_off}], {{%f40, %f41, %f42, %f43}};")


def emit_store_lo(e):
    _emit_unpack(e, "%p5")


def emit_store_hi(e):
    _emit_unpack(e, "%p6")


def emit_stage(e):
    emit_global(e)
    emit_store_lo(e)
    emit_store_hi(e)
