"""Seal a known-good prepared rank set. The input pack must match the published SHA list."""
import argparse
import hashlib
import mmap
import os
from pathlib import Path
import struct
import sys
import time

ENTRY = struct.Struct("<BBHI4QQQ32s")
MAGIC = b"TFDSV41P"
FILES = [f"L{i}" for i in range(43)] + ["top"]


def checked(data, count):
    if len(data) != count:
        raise ValueError("short read")
    return data


def snapshot(path):
    s = path.stat()
    return (s.st_size, s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns)


def envelope(root):
    """The index and headers consumed by the runtime planner, independent of file locations."""
    proof = hashlib.sha256()
    for p in sorted(root.glob("*.safetensors")):
        with p.open("rb") as f:
            n = struct.unpack("<Q", checked(f.read(8), 8))[0]
            if n > 1 << 28:
                raise ValueError("invalid header")
            proof.update(p.name.encode())
            proof.update(struct.pack("<QQ", p.stat().st_size, n))
            proof.update(checked(f.read(n), n))
    for p in sorted(root.glob("*.json")):
        proof.update(p.name.encode())
        proof.update(hashlib.sha256(p.read_bytes()).digest())
    return proof.digest()


def checkpoint(root, sums):
    expected = {k: bytes.fromhex(v) for v, k in (l.split(maxsplit=1) for l in sums.read_text().splitlines())}
    paths = sorted(root.glob("*.safetensors"))
    if len(paths) != 41 or set(expected) != {p.name for p in paths}:
        raise ValueError("incomplete model")
    initial = envelope(root)
    ids = [snapshot(p) for p in paths]
    checkpoint_sha = hashlib.sha256()
    start = time.monotonic()
    # Avoid displacing working sets while hashing hundreds of GB.
    with mmap.mmap(-1, 4 << 20) as buf:
        for i, p in enumerate(paths):
            size = ids[i][0]
            name = p.name.encode()
            checkpoint_sha.update(struct.pack("<Q", len(name)))
            checkpoint_sha.update(name)
            checkpoint_sha.update(struct.pack("<Q", size))
            shard = hashlib.sha256()
            fd = os.open(p, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
            try:
                n = 0
                while n < size:
                    got = os.readv(fd, (buf,))
                    if got != min(size - n, len(buf)):
                        raise ValueError(f"short data in {p.name}")
                    with memoryview(buf)[:got] as view:
                        shard.update(view)
                        checkpoint_sha.update(view)
                    n += got
            finally:
                os.close(fd)
            if shard.digest() != expected[p.name]:
                raise ValueError(f"unexpected weights {p.name}")
            print(f"verified {i+1}/{len(paths)} {time.monotonic()-start:.1f}s", file=sys.stderr, flush=True)
    if ids != [snapshot(p) for p in paths] or envelope(root) != initial:
        raise ValueError("input changed")
    return checkpoint_sha.digest() + initial


def header_digest(file):
    with file.open("rb") as f:
        start = checked(f.read(16), 16)
        magic, ver, n = struct.unpack("<8sII", start)
        if magic != MAGIC or ver != 2 or not 0 < n <= 100000:
            raise ValueError(file)
        h = hashlib.sha256(start)
        last = 0
        total = file.stat().st_size
        first = total
        for _ in range(n):
            card = checked(f.read(ENTRY.size), ENTRY.size)
            kind, rank, nl, pad, *shape, offset, size, sha = ENTRY.unpack(card)
            if not (kind < 5 and 1 <= rank <= 4 and nl > 0 and not pad and last <= offset and
                    not offset % 4096 and size > 0 and offset+size <= total and any(sha)):
                raise ValueError(f"invalid entry in {file}")
            first = min(first, offset)
            last = offset+size
            h.update(card)
            h.update(checked(f.read(nl), nl))
        if f.tell() > first:
            raise ValueError("overlapping data")
        return h.digest()


def catalog(rank):
    if rank.name not in ("rank0", "rank1"):
        raise ValueError(rank.name)
    key = checked(bytes.fromhex(rank.parent.name), 32)
    return key+b"".join(header_digest(rank/(name+".bin")) for name in FILES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sums", type=Path, help="verify the original model once, then output its pack and envelope SHA-256")
    a = parser.parse_args()
    b = checkpoint(a.root, a.sums) if a.sums else catalog(a.root)
    sys.stdout.buffer.write(b)
