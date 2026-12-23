"""Derive the image-bias prepared layers from a verified rank directory without a cold build.

Mia 0081 adds one tensor, L<i>.moe.bias_vl, after L<i>.moe.bias in the 40 backbone layers and
gives the directory a new key. Every other tensor is copied and checked against its stored SHA-256.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct

ENTRY = struct.Struct("<BBHI4QQQ32s")
MAGIC = b"TFDSV41P"
BACKBONE = 40
FILES = [f"L{i}" for i in range(43)] + ["top"]
CHUNK = 4 << 20
PAGE = 4096


def aligned(n):
    return (n + PAGE - 1) & ~(PAGE - 1)


def cards(f):
    magic, version, count = struct.unpack("<8sII", f.read(16))
    if magic != MAGIC or version != 2 or not 0 < count < 1000:
        raise ValueError("not a prepared layer")
    out = []
    for _ in range(count):
        kind, rank, length, _, *shape, offset, size, sha = ENTRY.unpack(f.read(ENTRY.size))
        out.append((f.read(length), kind, rank, shape, size, sha, offset))
    return out


def image_biases(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for i in range(BACKBONE):
        name = f"layers.{i}.ffn.gate.bias_vl"
        with (model / index[name]).open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n))[name]
            if meta["dtype"] != "F32" or len(meta["shape"]) != 1:
                raise ValueError(name)
            start, end = meta["data_offsets"]
            f.seek(8 + n + start)
            out[i] = f.read(end - start)
            if len(out[i]) != 4 * meta["shape"][0]:
                raise ValueError(name)
    return out


def convert(source, target, layer, bias):
    with source.open("rb") as f:
        old = cards(f)
    names = [c[0] for c in old]
    at = names.index(f"L{layer}.moe.bias".encode())
    _, kind, rank, shape, size, _, _ = old[at]
    if kind != 0 or size != len(bias) or f"L{layer}.moe.bias_vl".encode() in names:
        raise ValueError(source)
    new = old[:]
    new.insert(at + 1, (f"L{layer}.moe.bias_vl".encode(), kind, rank, shape, size, hashlib.sha256(bias).digest(), None))
    cursor = aligned(16 + sum(ENTRY.size + len(c[0]) for c in new))
    head = bytearray(struct.pack("<8sII", MAGIC, 2, len(new)))
    places = []
    for name, kind, rank, shape, size, sha, offset in new:
        head += ENTRY.pack(kind, rank, len(name), 0, *shape, cursor, size, sha) + name
        places.append((offset, cursor, size, sha))
        cursor = aligned(cursor + size)
    # Direct I/O keeps the serving processes' page cache in place.
    src = os.open(source, os.O_RDONLY | os.O_DIRECT)
    dst = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o644)
    try:
        with mmap.mmap(-1, CHUNK) as buf, memoryview(buf) as view:
            def write(data, where):
                n = aligned(len(data))
                view[:len(data)] = data
                view[len(data):n] = bytes(n - len(data))
                if os.pwrite(dst, view[:n], where) != n:
                    raise OSError("short write")

            write(head, 0)
            for offset, where, size, sha in places:
                if offset is None:
                    write(bias, where)
                    continue
                digest = hashlib.sha256()
                done = 0
                while done < size:
                    part = min(CHUNK, size - done)
                    if os.preadv(src, [view[:aligned(part)]], offset + done) < part:
                        raise OSError("short read")
                    digest.update(view[:part])
                    view[part:aligned(part)] = bytes(aligned(part) - part)
                    if os.pwrite(dst, view[:aligned(part)], where + done) != aligned(part):
                        raise OSError("short write")
                    done += part
                if digest.digest() != sha:
                    raise ValueError(f"digest mismatch in {source}")
        os.ftruncate(dst, cursor)
        os.fsync(dst)
    finally:
        os.close(src)
        os.close(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="<prepared>/<old key>/rank<r>")
    p.add_argument("target", type=Path, help="<prepared>/<new key>/rank<r>, which must not exist")
    p.add_argument("model", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.source.name != a.target.name:
        raise ValueError("rank mismatch")
    biases = image_biases(a.model)
    a.target.mkdir(parents=True)

    def one(name):
        source, target = a.source / f"{name}.bin", a.target / f"{name}.bin"
        layer = int(name[1:]) if name != "top" else BACKBONE
        if layer < BACKBONE:
            convert(source, target, layer, biases[layer])
        else:
            os.link(source, target)
        print(name, flush=True)

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(one, FILES))


if __name__ == "__main__":
    main()
