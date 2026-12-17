"""Small PTX emitter shared by the tiled-GEMM generators.

Keeping the register/label bookkeeping here means each format module only
describes how its weights are stored, not how PTX is spelled.
"""


class Emitter:
    def __init__(self):
        self.lines = []
        self._lh = 0

    def __call__(self, line):
        self.lines.append(line)

    def label(self, stem):
        self._lh += 1
        return f"{stem}{self._lh}"

    def text(self):
        return "\n".join(self.lines) + "\n"


def decode_half(e, src_reg, dst_reg, tmp):
    """fp16 in low 16 bits of `src_reg` -> f32 in `dst_reg`."""
    hreg = tmp.get("h", "%h0")
    e(f"    cvt.u16.u32 {hreg}, {src_reg};")
    e(f"    cvt.f32.f16 {dst_reg}, {hreg};")
