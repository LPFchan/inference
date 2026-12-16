"""Compare the patched indexer with independent CPU rounding and BF16 score kernels."""

import math
import torch
import triton
import triton.language as tl

from dsv41_zig_triton.scores_b import _scores_b
from dsv41_zig_triton.stream_rb import _stream_rb2
from tensorfold.families.deepseek_v41.cuda.csa2.compress import _index_k
from tensorfold.families.deepseek_v41.cuda.csa2.index import _scores
from tensorfold.families.deepseek_v41.cuda.csa2.rows import mx_load, mx_query, mx_store
from tensorfold.families.deepseek_v41.cuda.rope_fused import _rope


def reference(x):
    """Compute 4 E8M0 scales and 64 pairs of E2M1 codes per 128-wide row."""
    z = x.double().reshape(-1, 32)
    peak = z.abs().amax(dim=1).clamp_min(6 * 2.0**-126)
    exponents = (peak / 6).log2().ceil()
    scale = exponents.exp2()[:, None]
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    # Nearest even. argmin takes the first candidate in a tie.
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    distances = ((z / scale).abs()[:, :, None] - levels[order]).abs()
    unsigned = order[distances.argmin(dim=2)]
    codes = unsigned | (z.signbit().long() << 3)
    pairs = (codes[:, ::2] | (codes[:, 1::2] << 4)).reshape(-1, 64)
    packed = torch.cat([pairs, (exponents.long() + 127).reshape(-1, 4)], dim=1).byte()
    expanded = torch.copysign(levels[unsigned] * scale, z)
    return packed, expanded.reshape(-1, 128).bfloat16()


@triton.jit
def pack(X, Y, Q):
    i = tl.program_id(0)
    d = tl.arange(0, 128)
    k = tl.load(X + i * 128 + d)
    mx_store(Y, i.to(tl.int64), k)
    q = mx_query(tl.reshape(k, (2, 64)), 2)
    tl.store(Q + i * 128 + d, tl.reshape(q, (128,)))


@triton.jit
def unpack(Y, X):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    d = tl.arange(0, 128)
    k = mx_load(Y, i.to(tl.int64), i >= 0, d)
    tl.store(X + i[:, None] * 128 + d[None, :], k)


def check_values():
    x = torch.randn((2048, 128), dtype=torch.bfloat16)
    ties = torch.tensor([0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5,
                         5.0, 6.0, 0.5, 1.0, -1.0, 2.0, -3.0, 4.0])
    x[:251] = torch.cat([ties, -ties]).repeat(4) * torch.arange(-125., 126.).exp2()[:, None]
    x[251].zero_()
    x[252:256].fill_(6 * 2.0**-126)
    expected, expanded = reference(x)
    keys = torch.empty((len(x), 68), device="cuda", dtype=torch.uint8)
    q = torch.empty_like(x, device="cuda")
    k = torch.empty_like(q)
    pack[(len(x),)](x.cuda(), keys, q)
    unpack[(len(x) // 64,)](keys, k)
    torch.testing.assert_close(keys.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(k.cpu(), expanded, rtol=0, atol=0)
    torch.testing.assert_close(q.cpu(), expanded, rtol=0, atol=0)
    print("Packed bytes, expanded keys and queries match for 2,048 rows")


def index(n):
    return torch.arange(n, device="cuda", dtype=torch.int32)


def random_bf16(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


def check_attention_index(ratio):
    rows, heads, count = 5, 32, 1280
    page = 256 // ratio
    table = torch.randperm(count // page, device="cuda", dtype=torch.int32)
    paging = dict(PT=table, PSH=8 if ratio == 1 else 7)
    row_ids = table[index(count) // page] * page + index(count) % page
    pos = index(count * ratio)
    angles = torch.randn((count * ratio, 32), device="cuda")
    cs = torch.cat([angles.cos(), angles.sin()], dim=-1)
    x = random_bf16(count * ratio, 128)
    norm = random_bf16(128).float()
    packed = torch.empty((count, 68), device="cuda", dtype=torch.uint8)
    raw = random_bf16(count, 128)
    # KFP8 is the historical ABI flag for packed keys, independent of the
    # physical format. The false branch supplies ordinary BF16 for comparison.
    for compressed, cache in [(False, raw), (True, packed)]:
        _index_k[(count * ratio,)](
            x, 128, norm, cs, 64, cache, pos, 1e-20, ratio,
            **paging, KFP8=compressed, enable_fp_fusion=False,
        )
    expected, decoded = reference(raw.cpu())
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)
    k = decoded.cuda()
    q = random_bf16(rows, heads, 128)
    start = index(rows) + count * ratio - 101
    even, odd = q[..., 64::2].float(), q[..., 65::2].float()
    c, s = cs[start, None, :].chunk(2, -1)
    ref = q.clone()
    ref[..., 64::2] = even * c - odd * s
    ref[..., 65::2] = odd * c + even * s
    _, qref = reference(ref.cpu())
    qref = qref.cuda().view_as(q)
    _rope[(rows, heads // 4)](
        q, heads * 128, 128, q, heads * 128, 128, cs, 64, start, heads,
        64, 64, 32, 4, False, False, enable_fp_fusion=False,
    )
    torch.testing.assert_close(q, qref, rtol=0, atol=0)
    w = random_bf16(rows, heads)
    scale, ws = 1 / math.sqrt(128), 1 / math.sqrt(heads)
    scores = torch.einsum("rhd,nd->rhn", qref.float(), k[row_ids].float()).relu()
    scores = (scores * scale * (w.float() * ws)[:, :, None]).sum(dim=1)
    scores.masked_fill_(index(count)[None, :] >= (start[:, None] + 1) // ratio, -torch.inf)
    for op, gather in [(_scores, False), (_scores_b, False), (_scores, True)]:
        cand = torch.stack([
            torch.randperm(count // 8, device="cuda", dtype=torch.int32)
            for _ in range(rows)
        ])
        out, baseline = torch.empty_like(scores), torch.empty_like(scores)
        for flag, query, keys, dest in [(True, q, packed, out), (False, qref, k, baseline)]:
            op[(rows, count // 64)](
                query, w, heads, keys, dest, start, cand, count // 8, count, count,
                ratio, heads, 128, 64, ws, scale, gather,
                **paging, KFP8=flag, CBS=8 if gather else 0, num_warps=8,
            )
        ref = scores
        if gather:
            order = (cand[:, :, None] * 8 + index(8)[None, None, :]).view(rows, count)
            ref = torch.gather(scores, 1, order.long())
        torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(out, baseline, rtol=0, atol=0)

    stream = torch.empty(rows, 1024, device="cuda", dtype=torch.int64)
    baseline = torch.empty_like(stream)
    for flag, cache, buf in [(True, packed, stream), (False, k, baseline)]:
        _stream_rb2[((rows + 1) // 2, 1)](
            q, w, heads, cache, start, rows, buf, 1, ratio, heads, 128, 64, ws,
            scale, 16384, 512, 1024, **paging, KFP8=flag, num_warps=8,
        )
    torch.testing.assert_close(
        stream[:, :512].sort().values, baseline[:, :512].sort().values, rtol=0, atol=0
    )
    print(f"Ratio {ratio} passed paged stores, rotated queries, scores and streamed top 512")


if __name__ == "__main__":
    torch.manual_seed(1214)
    check_values()
    torch.manual_seed(1214)
    for compression in (1, 2):
        check_attention_index(compression)
