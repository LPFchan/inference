#!/usr/bin/env python3
"""Plan or assemble the SM121 split KV, index and prefill kernels for the 1214 two-Spark deployment."""

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def plans(directory):
    kernels = []
    for rank in (0, 1):
        plan = json.loads((directory / f"needs-r{rank}.json").read_bytes())
        require(plan["limit"] == 524288 and plan["slots"] in (4, 6, 8, 12), "unexpected plan dimensions")
        for item in plan["kernels"]:
            if item not in kernels:
                kernels.append(item)
    require(len(kernels) == 128, "unexpected rank plans")
    return dict(plan, kernels=kernels)


def signature(kernel):
    return json.dumps({k: v for k, v in kernel.items() if k != "launches"}, sort_keys=True)


def ring_size_of(plan):
    rings = {k["consts"]["RING"] for k in plan["kernels"] if k["fn"] in ("_kv_store", "_fused") and k["consts"]["RING"] >= 2048}
    require(rings in ({2048}, {4096}), f"unexpected RING set: {rings}")
    return next(iter(rings))


def selections(base, current):
    before, after = plans(base), plans(current)
    ring_size = ring_size_of(after)
    packed = []
    for item in before["kernels"]:
        c = item["consts"]
        if {"IK", "QI"}.intersection(item["runtime"]):
            require(c.get("KFP8"), "unrecognized index signature")
        if c.get("KFP8") or (item["fn"] == "_rope" and c["NOPE"] == 64):
            packed.append(item)

    previous = {signature(k) for k in before["kernels"]}
    main, ring = [], []
    for item in after["kernels"]:
        fn, c = item["fn"], item["consts"]
        if fn == "_pool_norm" or (fn == "_kv_store" and c["RATIO"]) or (fn == "_fused" and c["COMP"]):
            main.append(item)
        prior = copy.deepcopy(item)
        # Compressed records are now 288 bytes, aligned to 16. SWA keeps the old layout.
        if fn == "_kv_store" and c["RATIO"]:
            for name in ("v_stride", "s_stride"):
                require(prior["runtime"][name]["div16"] and c["PSH"] > 0, "unexpected split store")
                prior["runtime"][name]["div16"] = False
        if ring_size == 2048 and fn in ("_kv_store", "_fused") and c["RING"] == 2048:
            prior["consts"]["RING"] = 4096
            if not c.get("COMP"):
                ring.append(item)
        require(signature(prior) in previous, f"unknown kernel signature for {fn}")
    expected_ring = 3 if ring_size == 2048 else 0
    require((len(packed), len(ring), len(main)) == (29, expected_ring, 27),
            f"unexpected kernel sets: {(len(packed), len(ring), len(main))}")
    out = {"index": dict(before, kernels=packed), "main": dict(after, kernels=main)}
    if ring:
        out["ring"] = dict(after, kernels=sorted(ring, key=signature))
    return out


def plan_build(base, current, work):
    inputs = selections(base, current)
    work.mkdir(exist_ok=True)
    for name, plan in inputs.items():
        (work / f"{name}.json").write_text(json.dumps(plan, indent=1 if name == "ring" else None))


def compiled_key(k):
    return k["fn"], json.dumps(k["consts"], sort_keys=True), json.dumps(k["params"], sort_keys=True)


def packed_index(k):
    c = k["consts"]
    return c.get("KFP8", {}).get("int") == 1 or (k["fn"] == "_rope" and c["NOPE"]["int"] == 64)


def assemble(base, current, work):
    """Use a new tree. Even though the Triton signature is unchanged, the index stride has changed."""
    selected = selections(base, current)
    ring_size = ring_size_of(plans(current))
    group_names = tuple(selected.keys())
    for name, plan in selected.items():
        require(plan == json.loads((work / f"{name}.json").read_bytes()), "compile inputs have changed")
    manifest = json.loads((base / "aot/aot.json").read_bytes())
    groups = {name: json.loads((work / name / "aot.json").read_bytes())["kernels"]
              for name in group_names}
    retained, expected = [], []
    expected_index = []
    for k in manifest["kernels"]:
        c, fn = k["consts"], k["fn"]
        if packed_index(k):
            expected_index.append(k)
            continue
        store = fn == "_kv_store" and c["RATIO"]["int"]
        fused = fn == "_fused" and c["COMP"]["int"]
        if not (store or fused or fn == "_pool_norm"):
            retained.append(k)
        if fused and c["PSH"]["int"]:
            continue  # omit signatures for the unsplit attention path
        new = copy.deepcopy(k)
        if store:
            for v in new["params"]:
                if v["name"] in ("v_stride", "s_stride"):
                    require(not v["div16"], "unexpected original store alignment")
                    v["div16"] = True
        if ring_size == 2048 and fn in ("_kv_store", "_fused") and c["RING"]["int"] == 4096:
            new["consts"]["RING"]["int"] = 2048
        elif not (fused or store or fn == "_pool_norm"):
            continue
        expected.append(new)
    require(len(retained) == 72, "unexpected original assets")
    require(set(map(compiled_key, expected_index)) == set(map(compiled_key, groups["index"])),
            "index ABI changed")
    main_and_ring = groups["main"] + groups.get("ring", [])
    require(set(map(compiled_key, expected)) == set(map(compiled_key, main_and_ring)),
            "incompatible store or prefill ABI")
    previous = {k["hash"] for k in manifest["kernels"]}
    manifest["kernels"] = retained.copy()
    for name, kernels in groups.items():
        require(not any(k["hash"] in previous for k in kernels), f"stale {name} kernel")
        for k in kernels:
            require(k["shared"] <= 101376, f"{k['name']} exceeds SM121 shared memory: {k['shared']}")
        manifest["kernels"].extend(kernels)
    expected_total = 131 if ring_size == 2048 else 128
    require(len(manifest["kernels"]) == len(set(map(compiled_key, manifest["kernels"]))) == expected_total,
            f"missing or duplicate signature: {len(manifest['kernels'])} != {expected_total}")

    out = work / "assets"
    require(not out.resolve().is_relative_to(base.resolve()), "cannot stage under original assets")
    shutil.copytree(base, out)
    for directory, kernels in groups.items():
        for k in kernels:
            require(not k["global_scratch"] and not k["profile_scratch"], "unexpected scratch")
            name = k["hash"] + ".cubin"
            source = work / directory / "cubins" / name
            dest = out / "aot/cubins" / name
            if not dest.exists():
                shutil.copyfile(source, dest)
            require(source.read_bytes() == dest.read_bytes(), "conflicting cubins")
    for k in manifest["kernels"]:
        require((out / "aot/cubins" / (k["hash"] + ".cubin")).is_file(), "missing compiled binary")
    for rank in (0, 1):
        name = f"needs-r{rank}.json"
        shutil.copyfile(current / name, out / name)
    data = (json.dumps(manifest, indent=1) + "\n").encode()
    (out / "aot/aot.json").write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), out / "aot/aot.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "assemble"])
    parser.add_argument("base", type=Path, help="original split FP8 assets")
    parser.add_argument("current", type=Path, help="new rank manifests")
    parser.add_argument("work", type=Path, help="fresh directory for the build")
    args = parser.parse_args()
    fn = plan_build if args.action == "plan" else assemble
    fn(args.base, args.current, args.work)
