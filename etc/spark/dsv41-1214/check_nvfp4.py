#!/usr/bin/env python3
"""Exercise the compiled SM121 split writers and both gather paths on synthetic BF16 data, with no model loaded."""

import argparse
import ctypes as ct
import json
import struct
from pathlib import Path

import torch


def check(code):
    if code:
        raise RuntimeError(f"CUDA driver error {code}")


def load(path, name):
    module, func = ct.c_void_p(), ct.c_void_p()
    check(cuda.cuModuleLoad(ct.byref(module), bytes(path)))
    check(cuda.cuModuleGetFunction(ct.byref(func), module, name.encode()))
    return func


def launch(func, count, threads, shared, args):
    values = []
    for value in args:
        if isinstance(value, int):
            values.append(ct.c_int(value))
        else:
            values.append(ct.c_void_p(None if value is None else value.data_ptr()))
    ptrs = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    check(cuda.cuLaunchKernel(func, count, 1, 1, threads, 1, 1, shared, stream, ptrs, None))


def run(desc, count, **params):
    func = load(aot / "cubins" / (desc["hash"] + ".cubin"), desc["name"])
    if desc["shared"] > 48000:
        check(cuda.cuFuncSetAttribute(func, 8, desc["shared"]))
    args = [params[p["name"]] for p in desc["params"]]
    # The compiler appends two scratch arguments to this ABI.
    assert not desc["global_scratch"] and not desc["profile_scratch"]
    launch(func, count, desc["num_warps"] * 32, desc["shared"], args + [None, None])


def reference(values):
    x = values.cpu().bfloat16().float().reshape(-1, 16)
    scales = (x.abs().amax(1).clamp(min=6 / 512) / 6).to(torch.float8_e4m3fn)
    magnitudes = x.abs() / scales.float()[:, None]
    codes = torch.zeros_like(magnitudes, dtype=torch.uint8)
    # Round ties to the code with even low bit.
    for i, threshold in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5)):
        codes += magnitudes >= threshold if i % 2 else magnitudes > threshold
    codes |= x.signbit().byte() * 8
    pairs = codes[:, ::2] | (codes[:, 1::2] << 4)
    return torch.cat((pairs.reshape(-1, 256), scales.view(torch.uint8).reshape(-1, 32)), dim=1)


def store_test(desc, oracle):
    consts = desc["consts"]
    ratio = consts["RATIO"]["int"]
    rows = consts["ROWS"]["int"]
    assert ratio in (1, 2) and consts["PSH"]["int"] == (8 if ratio == 1 else 7)
    pages, count, start = 32, 1024, 5120
    checked = 0
    for rotation in range(3):
        tokens = torch.arange(count, dtype=torch.int64)
        slots = tokens % 4 if rows else tokens * 0
        if rows:
            slots[tokens % 79 == 0] = -1
        absolute = tokens + start
        pos = absolute if rows else torch.tensor([start], dtype=torch.int32)
        table = torch.randperm(4 * pages, dtype=torch.int32)
        physical = (table[slots * pages + absolute // 256].long() * 256 + absolute % 256) // ratio
        valid = (slots >= 0) & ((absolute + 1) % ratio == 0)
        x = torch.randn(count, 512, dtype=torch.bfloat16)
        x[:128] = torch.tensor([6., 0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., -.75, -.25,
                               -2.5, -5., -6., -.01, .02]).repeat(32)
        x[128:136, :448] = 0.
        cu = torch.zeros(4 * pages * 256 // ratio, 288, dtype=torch.uint8)
        actual = torch.zeros_like(cu)
        if rotation == 2:
            angles = torch.randn(count + start, 32)
            cs = torch.cat((angles.cos(), angles.sin()), 1)
        else:
            a = torch.full((count + start, 32), float(rotation))
            cs = torch.cat((1. - a, a), 1)
        sl = slots if rows else None
        run(desc, count, LAT=x, l_stride=512, CS=cs, cs_stride=64, V=actual, S=actual[:, 256:],
            v_stride=288, s_stride=288, POS=pos, PT=table, SL=sl, PTS=pages)
        launch(oracle, count, 256, 0, [x, cs, cu, pos, table, sl, pages, ratio, 4 * pages])
        torch.cuda.synchronize()
        z = x[valid].float()
        u, v = z[:, 448::2].clone(), z[:, 449::2].clone()
        cos, sin = cs[absolute[valid] // ratio * ratio].chunk(2, dim=1)
        z[:, 448::2], z[:, 449::2] = u * cos - v * sin, u * sin + v * cos
        used = physical[valid]
        expected = torch.zeros_like(actual, device="cpu")
        expected[used.cpu()] = reference(z)
        assert torch.equal(actual.cpu(), expected), desc["hash"]
        assert torch.equal(actual, cu), desc["hash"]
        checked += len(used)
    return checked


def check_gathers(fatbin):
    # longpf.merge copies each split's first 512 raw int64 score keys.
    # The selector's keys combine the score and the position. Decoding the
    # bytes as FP4 can produce out-of-range positions or silently lose hits.
    copy = load(fatbin, "_ZN13dsv41_kvsplit13gather_kernelEPKhjPKjjPh")
    for splits in (2, 9, 10, 13, 16):
        n = 37 * splits
        keys = torch.empty((n, 1024), dtype=torch.int64)
        positions = torch.arange(n * 512).reshape(n, 512) % 262144
        scores = torch.randn(n, 512).view(torch.int32).long()
        keys[:, :512] = (scores << 32) + (0x7fffffff - positions)
        keys[::4, 511] = -(1 << 63)
        keys[:, 512:] = -1
        out = torch.zeros((n, 512), dtype=torch.int64)
        even = torch.arange(n, dtype=torch.int32) * 2
        launch(copy, 128, 256, 0, [keys, 4096, even, n, out])
        assert torch.equal(out, keys[:, :512]), f"streamed index gather corrupted {splits} splits"

    # Only the union of selected KV rows is converted from 288 to 584 bytes.
    unpack = load(fatbin, "nvkv_gather")
    raw = reference(torch.randn(151, 512)).cuda()
    phys = torch.randint(0, len(raw), (613,), dtype=torch.int32)
    wire = torch.zeros(len(phys), 584, dtype=torch.uint8)
    launch(unpack, 32, 256, 0, [raw, 584, phys, len(phys), wire])
    rows = raw[phys.long()]
    assert torch.equal(wire[:, :448:2], rows[:, :224])
    assert torch.equal(wire[:, 1:448:2], rows[:, 256:284].repeat_interleave(8, 1))
    rope = rows[:, 224:256]
    codes = torch.stack((rope & 15, rope >> 4), -1).reshape(len(rows), 64)
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    value = table[(codes & 7).long()] * torch.where(codes >= 8, -1., 1.)
    scales = rows[:, 284:288].view(torch.float8_e4m3fn).float()
    want = (value * scales.repeat_interleave(16, 1)).bfloat16()
    assert torch.equal(wire[:, 448:576].view(torch.bfloat16), want)
    assert torch.all(wire[:, 576:] == 255)
    print("Raw long-prefill keys and NVFP4 union rows verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aot", type=Path, help="directory with aot.json and cubins/")
    parser.add_argument("fatbin", type=Path, help="new dsv41_kvsplit.fatbin")
    options = parser.parse_args()
    aot = options.aot
    torch.manual_seed(1214)
    torch.set_default_device("cuda")
    cuda = ct.CDLL("libcuda.so.1")
    anchor = torch.empty(1)
    oracle = load(options.fatbin, "nvkv_store")
    kernels = json.loads((aot / "aot.json").read_text())["kernels"]
    writers = [k for k in kernels if k["fn"] == "_kv_store" and k["consts"]["RATIO"]["int"]]
    assert len(writers) == 4
    total = sum(store_test(k, oracle) for k in writers)
    assert total == 9159
    print("NVFP4 packed rows verified", total)
    check_gathers(options.fatbin)
