"""Q5_K stage: one u8 per weight (0..31), 32 bytes per 32-value chunk, and a
packed (scale, min) u32 per chunk.  A thread owns values 8g..8g+7, so groups
0..1 write in the lo BK_S=16 phase and groups 2..3 in the hi BK_S=16 phase.
Uses pure-LOP zero-I2F magic-bias unpacking.
"""

from .ptx import decode_half

NAME = "q5k"
HAS_MIN = True


def emit_global(e):
    # q_ptr + (row*nb + chunk)*32 + group*8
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


def _emit_unpack(e, pred):
    e("    and.b32 %r34, %r33, 0xffff;")
    decode_half(e, "%r34", "%f52", {"h": "%h0"})
    e("    shr.u32 %r34, %r33, 16;")
    decode_half(e, "%r34", "%f53", {"h": "%h1"})
    e("    fma.rn.f32 %f53, %f52, 0fCB000000, %f53;")  # min - 8388608.0f * scale
    for half_off, src in [(0, "%r38"), (16, "%r39")]:
        for i in range(4):
            sh = 8 * i
            if sh:
                e(f"    shr.u32 %r35, {src}, {sh};")
                e("    and.b32 %r35, %r35, 0xff;")
            else:
                e(f"    and.b32 %r35, {src}, 0xff;")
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
