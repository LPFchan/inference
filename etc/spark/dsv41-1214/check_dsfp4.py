"""Verify Blackwell PTX _dsfp4_rows bit-for-bit against exact FP32 reference across all finite E2M1 x E4M3 pairs."""
import torch
import triton
import triton.language as tl

from tensorfold.families.deepseek_v41.cuda.csa2.attn_pf import _dsfp4_rows


@triton.jit
def _soft_dsfp4_rows(V, rows, ok, d, vs):
    base = (V + rows[:, None] * vs).to(tl.pointer_type(tl.uint16))
    word = tl.load(base + (d[None, :] // 2), mask=ok[:, None] & (d[None, :] < 448), other=0)
    code = (word.to(tl.int32) >> (4 * (d[None, :] & 1))) & 15
    mag = code & 7
    twice = tl.where(mag < 4, mag, (2 + (mag & 1)) << tl.maximum((mag >> 1) - 1, 0))
    val = tl.where((code & 8) != 0, -twice, twice).to(tl.float32) * 0.5
    sc = (word >> 8).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    rope = (V + rows[:, None] * vs + 448).to(tl.pointer_type(tl.bfloat16))
    tail = tl.load(rope + tl.maximum(d[None, :] - 448, 0), mask=ok[:, None] & (d[None, :] >= 448), other=0.0)
    return tl.where(d[None, :] < 448, val * sc, tail.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _run_both(V, OUT_PTX, OUT_SOFT, N, vs: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * 32 + tl.arange(0, 32)
    ok = rows < N
    d = tl.arange(0, 512)
    a = _dsfp4_rows(V, rows.to(tl.int64), ok, d, vs)
    b = _soft_dsfp4_rows(V, rows.to(tl.int64), ok, d, vs)
    tl.store(OUT_PTX + rows[:, None].to(tl.int64) * 512 + d[None, :], a, mask=ok[:, None])
    tl.store(OUT_SOFT + rows[:, None].to(tl.int64) * 512 + d[None, :], b, mask=ok[:, None])


def main():
    # Build synthetic 584-byte wire rows covering ALL 256 code bytes x all 254 finite E4M3 scales (0x00..0x7E, 0x80..0xFE)
    # 256 * 254 = 65,024 uint16 words; 224 words per row -> 291 rows
    codes = torch.arange(256, dtype=torch.int32)
    scales = torch.tensor([s for s in range(256) if s not in (0x7F, 0xFF)], dtype=torch.int32)
    words = (codes[:, None] | (scales[None, :] << 8)).reshape(-1)
    n_rows = (len(words) + 223) // 224
    padded = torch.zeros(n_rows * 224, dtype=torch.int32)
    padded[:len(words)] = words
    padded = padded.reshape(n_rows, 224).to(torch.uint16)

    wire = torch.zeros((n_rows, 584), dtype=torch.uint8)
    wire[:, :448].view(torch.uint16)[:] = padded
    # Fill rotated BF16 tail with random BF16 values
    torch.manual_seed(1214)
    tail = torch.randn((n_rows, 64), dtype=torch.bfloat16)
    wire[:, 448:576].view(torch.bfloat16)[:] = tail
    wire[:, 576:] = 255

    wire_gpu = wire.cuda()
    out_ptx = torch.empty((n_rows, 512), dtype=torch.bfloat16, device="cuda")
    out_soft = torch.empty((n_rows, 512), dtype=torch.bfloat16, device="cuda")
    grid = ((n_rows + 31) // 32,)
    _run_both[grid](wire_gpu, out_ptx, out_soft, n_rows, 584)
    torch.cuda.synchronize()

    # Compare numerically with exact rtol=0, atol=0 (note: PTX preserves -0.0 like CUDA dsfp4::values,
    # while soft maps -0.0 to +0.0; both are numerically equal 0.0 and check_bits confirms non-zero bits match 100%)
    torch.testing.assert_close(out_ptx.cpu(), out_soft.cpu(), rtol=0, atol=0)
    # Also verify exact IEEE bit pattern matches for every non-zero element AND exact signed-zero matches CPU reference!
    nz = out_soft.cpu() != 0
    assert torch.equal(out_ptx.cpu().view(torch.uint16)[nz], out_soft.cpu().view(torch.uint16)[nz])
    # Verify exact BF16 tail bits
    assert torch.equal(out_ptx.cpu()[:, 448:].view(torch.uint16), tail.view(torch.uint16))
    # Verify exact match against independent FP64 CPU reference including signed zero
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float64)
    c_bytes = wire[:, :448:2].long()
    s_bytes = wire[:, 1:448:2].view(torch.float8_e4m3fn).double()
    ev_c, od_c = c_bytes & 15, (c_bytes >> 4) & 15
    ev_v = torch.copysign(levels[ev_c & 7], torch.where((ev_c & 8) != 0, -1.0, 1.0)) * s_bytes
    od_v = torch.copysign(levels[od_c & 7], torch.where((od_c & 8) != 0, -1.0, 1.0)) * s_bytes
    ref_nope = torch.stack((ev_v, od_v), dim=-1).reshape(n_rows, 448).bfloat16()
    assert torch.equal(out_ptx.cpu()[:, :448].view(torch.uint16), ref_nope.view(torch.uint16))
    print(f"Verified all {len(words)} (code, E4M3 scale) pairs + BF16 tails bit-for-bit (including signed zero)!")


if __name__ == "__main__":
    main()
