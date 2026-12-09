"""Tests for KVCacheStore: content-hash KV cache with RAM→disk tiering."""

import tempfile
from pathlib import Path

from grimoire.cache.kv_cache_store import KVCacheStore, KV_PREFIX, KV_SUFFIX


def _make_ids(n: int, seed: int = 0) -> list:
    return [(seed + i) % 32000 for i in range(n)]


def test_hash_prefix_incorporates_tokens_kv_type_and_fa_window():
    store = KVCacheStore()
    h = store.hash_prefix(_make_ids(100))
    assert len(h) == 16
    assert h == store.hash_prefix(_make_ids(100))
    assert h != store.hash_prefix(_make_ids(100, 1))
    assert h != store.hash_prefix(_make_ids(50))
    assert (
        KVCacheStore(kv_k_type="q8_0", kv_v_type="q8_0").hash_prefix(_make_ids(100))
        != KVCacheStore(kv_k_type="turbo4", kv_v_type="turbo4").hash_prefix(_make_ids(100))
    )
    assert (
        KVCacheStore(fa_window=2048).hash_prefix(_make_ids(100))
        != KVCacheStore(fa_window=4096).hash_prefix(_make_ids(100))
    )


def test_ram_lookup_and_lru_eviction_under_cap():
    with tempfile.TemporaryDirectory() as d:
        store = KVCacheStore(ram_dir=d, cap=2)
        h1, h2, h3, missing = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16, b"\x04" * 16
        store.register(missing)
        assert missing not in store.ram
        for h in (h1, h2):
            store.ram_path(h).write_text("data")
            store.register(h)
        assert store.lookup(h1) is not None  # bumps h1 above h2
        store.ram_path(h3).write_text("x")
        store.register(h3)
        assert store.lookup(h1) is not None
        assert store.lookup(h2) is None
        assert store.lookup(h3) is not None


def test_disk_fallback_and_promote_to_ram():
    with tempfile.TemporaryDirectory() as ram, tempfile.TemporaryDirectory() as disk:
        store = KVCacheStore(ram_dir=ram, disk_dir=disk, cap=4)
        h = b"\xcc" * 16
        dp = store.disk_path(h)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("disk content")
        found = store.lookup(h)
        assert found is not None and found.name == dp.name
        rp = store.promote_to_ram(h, dp)
        assert rp is not None and rp.read_text() == "disk content"
        assert h in store.ram


def test_manifest_persists_across_restart_and_drops_missing_files():
    with tempfile.TemporaryDirectory() as ram, tempfile.TemporaryDirectory() as disk:
        store = KVCacheStore(ram_dir=ram, disk_dir=disk)
        kept, gone = b"\xab" * 16, b"\xac" * 16
        for h in (kept, gone):
            dp = store.disk_path(h)
            dp.parent.mkdir(parents=True, exist_ok=True)
            dp.write_text("persistent")
            store.disk[h] = dp
        store._save_manifest()
        store.disk_path(gone).unlink()

        store2 = KVCacheStore(ram_dir=ram, disk_dir=disk)
        assert kept in store2.disk and store2.lookup(kept) is not None
        assert gone not in store2.disk


def test_disk_cleanup_removes_stray_files_and_evicts_over_budget():
    with tempfile.TemporaryDirectory() as ram, tempfile.TemporaryDirectory() as disk:
        store = KVCacheStore(ram_dir=ram, disk_dir=disk, disk_budget_gb=0.0001)
        stray = Path(disk) / f"{KV_PREFIX}deadbeef{KV_SUFFIX}"
        stray.write_text("stray")
        for h in (b"\xae" * 16, b"\xaf" * 16):
            dp = store.disk_path(h)
            dp.parent.mkdir(parents=True, exist_ok=True)
            dp.write_text("x" * 200000)
            store.disk[h] = dp
        store._cleanup_disk()
        assert not stray.exists()
        assert len(store.disk) <= 1


def test_discard_and_clear_remove_ram_and_disk_entries():
    with tempfile.TemporaryDirectory() as ram, tempfile.TemporaryDirectory() as disk:
        store = KVCacheStore(ram_dir=ram, disk_dir=disk)
        h1, h2 = b"\xca" * 16, b"\xda" * 16
        for h in (h1, h2):
            rp, dp = store.ram_path(h), store.disk_path(h)
            rp.parent.mkdir(parents=True, exist_ok=True)
            dp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text("ram")
            dp.write_text("disk")
            store.ram[h], store.disk[h] = rp, dp

        store.discard(h1)
        assert h1 not in store.ram and h1 not in store.disk
        assert not store.ram_path(h1).exists() and not store.disk_path(h1).exists()

        store.clear()
        assert len(store.ram) == 0 and len(store.disk) == 0
        assert store.ram_dir.exists()
