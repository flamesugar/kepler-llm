"""Q4_K stage: 16 packed bytes per 32 weights, with a separate fp16 scale and
fp16 negated min per 32-value chunk (two arrays, not interleaved).  Byte i holds
value i in the low nibble and value i+16 in the high nibble, so a thread that
owns bytes 4g..4g+3 writes values 4g..4g+3 and 4g+16..4g+19.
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


def emit_store(e):
    e("    and.b32 %r34, %r33, 0xffff;")
    decode_half(e, "%r34", "%f24", {"h": "%h0"})
    e("    shr.u32 %r34, %r33, 16;")
    decode_half(e, "%r34", "%f25", {"h": "%h1"})
    # value = scale*nibble + min
    for half_idx, bit_off in [(0, 0), (64, 4)]:
        for i in range(4):
            if i == 0 and bit_off == 0:
                e("    mov.u32 %r35, %r31;")
            else:
                e(f"    shr.u32 %r35, %r31, {8 * i + bit_off};")
            e("    and.b32 %r35, %r35, 0xf;")
            e(f"    cvt.rn.f32.u32 %f{40 + i}, %r35;")
            e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f24, %f25;")
        e(f"    st.shared.v4.f32 [%r36+{half_idx}], {{%f40, %f41, %f42, %f43}};")


def emit_stage(e):
    emit_global(e)
    emit_store(e)
