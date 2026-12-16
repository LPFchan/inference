# Reloading the two Spark ranks

Use the resident loader to restart **the same build on the same weights**
between tests. Each container keeps a handle to one 99.3 GiB allocation.
Both TensorFold processes exit before their replacements start. The new
processes reconstruct the tensor addresses, open fresh NCCL connections
and begin with empty KV state. The vision sidecar stays running. The
handle cannot survive stopping the container or switching models.

Expect a cold read for the first launch, a new image, a changed model
or a restart of the systemd unit. Use the ordinary loader for development
with a changing checkpoint. See [deployment and rollback](../README.md).

## Before a reload

The command discards cached conversations. Run on an idle, drained pair.
The default expects a private listener on spark2. For a public listener,
confirm that both Grimoire names can reach the hosted fallback, drain
traffic, then add `--public` to both commands. OpenCode Go serves stock
1214 without Keys while the local engine is down.

Run [reload.py](reload.py) on spark2. Confirm the intended service
and image against the deployment log first.

```sh
unit=dsv41-1214-tensorfold
invocation=$(systemctl --user show "$unit" -p InvocationID --value)
image=$(docker inspect -f '{{.Config.Image}}' dsv41-1214-exl3-tf)
python3 reload.py "$invocation" "$image" --check
python3 reload.py "$invocation" "$image"
```

Check for **new PIDs on both ranks**, a generation increment, unchanged
layout digests and the expected answer. The initial status check leaves
both processes running. The second command checks for idle before and
after opening the control channels, then coordinates both ranks over
local Docker and the existing direct SSH
link. It opens no control port. Each container accepts commands through
a private Unix socket under `/run/tf-weight-bank`.

Both children can log `StopRequested` and exit 70 when the owner requests
the coordinated stop. Expect a subsequent spawn and a `reused` message
with the same layout on each rank. An unplanned exit is a failure.

If either rank cannot start, inspect both logs before retrying. Allow the
owner's 25-second reservation to expire. If a rank has no child at expiry,
its owner exits. Check the service invocation and restart count. Once
both ranks are down, use the cold service start or the verified fallback
image. Never start a second pair on the same GPUs.

## Measurements

On the same pair, a fresh start of the original FP4 image took about
763 s from rank startup through calibration. Most of the time went into
reading and hashing the source checkpoint on each rank. With pinned
prepared weights the new image took 161 s on its first run, including
calibration. On the public launch with calibration cached, 135 s elapsed
from rank 0 spawn to the first successful health check. A machine reboot
or container replacement still needs a cold read. The one-time snapshot
build and image transfer are separate.

We then restarted both idle rank processes eight times. The last five
runs used the final private command above. Every request had zero cached
prompt tokens and returned the expected answer (`192`).

| Wall time, seconds | Fastest | Median | Slowest |
| --- | ---: | ---: | ---: |
| Both old ranks stopped to health, including launch | 3.716 | 3.795 | 3.843 |
| Prepare through stop, replacement and health | 5.122 | 5.211 | 5.266 |
| Prepare through first correct reply | 5.525 | 5.658 | 5.670 |
| Whole command on spark2, including preflight and verification | 6.813 | 6.874 | 6.898 |

The private command ran with the listener bound to loopback. The public
mode adds two seconds to confirm the drained state. These timings cover
fresh engine processes on an unchanged build. They exclude any manual
traffic drain or subsequent prompt evaluation.

## Build a verified snapshot

Use the [FP4 build inputs](../README.md#build-the-two-rank-engine).
Apply [resident.patch](resident.patch) **after** the progress and FP4
patches and **before** building either ARM executable. It adds the
opt-in resident path and leaves the ordinary reader available when
`TF_DSV41_WEIGHT_BANK` is absent. The entrypoint sets this private
variable for its child process only. Use the same CUDA kernels, AOT
manifest and settings as the ordinary FP4 image.

For host tests, apply [host-qa.patch](../host-qa.patch) and then
[qa.patch](qa.patch) in a separate copy of the patched runtime tree.
The latter counts the new environment setting. Run the suites in the build
instructions. Run `python3 -B check_owner.py` on Linux with Python 3.11+
to exercise the handoff, changed inputs, cancelled reloads and manifest
parsing without CUDA.

Start from trusted prepared directories produced by the ordinary loader
on these exact Keys weights. Require each rank's log to show 44 files
read, no misses and no writes. Use the rank key in that log. Never
generate a new pin just to work around a mismatch.

1. Copy [pin.py](pin.py) to both hosts. Use a **new** image build
   directory on spark2 with this [Dockerfile](Dockerfile), [bank.py](bank.py),
   `pin.py` and the two new binaries. Define `MODEL_DIR` as the verified
   Keys model tree and `SUMS` as `~/dsv41-1214/mia/keys/model.sha256`.
   The latter names the 41 edited or retained shards, relative to the
   model root. The following scan checks every shard and calculates the
   engine's aggregate pack digest once. It took 214 s on spark2.

   ```sh
   set -euC
   mkdir snapshot
   python3 -IB pin.py "$MODEL_DIR" --sums "$SUMS" >snapshot/pack
   ```

2. On each host set `RANK_DIR` to the corresponding directory of the form
   `<prepared>/<key>/rank0` or `<prepared>/<key>/rank1`. Run the following
   command and transfer the two outputs verbatim to spark2's build
   directory under `snapshot/rank0` and `snapshot/rank1` respectively.

   ```sh
   set -euC
   python3 -IB pin.py "$RANK_DIR" >"$(basename "$RANK_DIR")"
   ```

3. Compare these digests with the original deployment before reproducing
   that image. The binary snapshot is specific to the model and rank
   directories. It carries hashes only.

   ```text
   55a4b018a86152d4e600fad8af8917114b60cd1d8eb3a0685fe13fb4a87c7b72  snapshot/pack
   986735213455c14ceeda7abd4272b817a04fc91b7b13f905576bec2c60afba83  snapshot/rank0
   0bed60813d51d9d3eb44f8b22b5a3e1732c4d34bb55fa0b4cb30980d6f82c419  snapshot/rank1
   9281341c3a8f21a836076dddb5bbcaafd0d86970c8a46ada52cda785649902bb  tensorfold-dsv41
   0b273730b143e6927bb3580b1e0c0e0d239803f53cf50ec32a99094919f9876a  tf-dsv41
   ```

4. Build from the verified local base. The tag covers both executables,
   the wrapper, the Dockerfile and the three pins.

   ```sh
   set -eu
   sha() { sha256sum "$1" | cut -d' ' -f1; }
   id=$(sha256sum Dockerfile tensorfold-dsv41 tf-dsv41 bank.py pin.py \
       snapshot/pack snapshot/rank0 snapshot/rank1 | sha256sum | cut -c1-12)
   image="tensorfold-dsv41:ramhot-$id"
   docker buildx build --network none --provenance=false --load \
     --build-arg SOURCE_DATE_EPOCH=0 --build-arg IDENT="$id" \
     --build-arg BINARY_SHA="$(sha tensorfold-dsv41)" \
     --build-arg WORKER_SHA="$(sha tf-dsv41)" -t "$image" .
   ```

5. Transfer the image to spark1. Compare the layer digests, image config,
   both binary hashes, both asset trees and `tf-dsv41 plan` on both hosts.
   Keep the prepared layers, model and Engram paths. Use separate session
   and runtime cache directories for this image. Dry-run the launch before
   applying the settings.

## Guarantees and limits

The pinned prepared files become authoritative for the loaded weights.
On each cold start the loader checks the model metadata, the rank key, the
ordered header of each prepared file and every tensor payload against
SHA-256. A missing or changed prepared tensor fails startup. The cold path
does not rescan the original 41 weight payloads. Keep that tree immutable.

The owner passes the CUDA virtual memory handle over an inherited Unix
socket and retains the file descriptor. The child maps the allocation
read-only, checks the offsets, names, shapes and in-place forms against
the original layout digest, then rebuilds private runtime state. Warm
restarts require the same executable, launch arguments and unchanged
read-only model, asset and Engram mounts. The KV cache, graphs and
connections belong to the new processes. The server reuses its measured
calibration table on disk.
