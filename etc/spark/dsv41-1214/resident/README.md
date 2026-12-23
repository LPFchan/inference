# Reloading the two Spark ranks

Each Spark holds a sealed, read-only 99.3 GiB CUDA allocation. Choose the
operation that matches the change. Both operations restart the inference
processes with empty KV caches and new NCCL connections.

- [reload.py](reload.py) replaces the processes inside the same two
  containers. The vision sidecar keeps running.
- [image_swap.py](image_swap.py) replaces both rank containers. With
  `--fast` it prepares the new containers while the old ones serve and
  keeps the vision encoder running. The ordinary path also replaces vision.
  A temporary process on each Spark holds its own allocation until the
  new image imports it.
- An ordinary service restart, reboot, changed layout or different
  checkpoint needs a cold load. See [deployment and rollback](../README.md).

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

## Switch compatible images

The previous `ramhot` owner cannot export weights. It needs one cold
start into a transfer-capable image. On spark2 the migration directory is
`~/dsv41-1214/mia/keys/mia-resident.HeLVV2ZP`. It contains the verified
`bridge` and `mia14b` bundles, including launch environments and prepared
markers. The bridge runs the previous binaries with both pacing flags
off. The target runs new binaries with both flags on. Each pair uses the
same session and runtime mounts with the `-mia14` suffix. The image wrapper
disables disk sessions.

Apply [launcher.patch](launcher.patch) to the local recipe first. Then
apply [standby.patch](standby.patch) to that tree. Both patches are
installed on spark2. For a rebuild, check each patch with
`git apply --check` before applying it to the stopped recipe. Keep
`start.sh`, `stop.sh` and `scripts/nodes.sh` executable.
The launcher consumes a one-use 60-second marker created after the
coordinator confirms that both hosts are holding a sealed allocation.
It checks the image, deadline and both local sockets. Credit only 99
whole GiB of held memory toward the launcher's initial free-memory
check. An ordinary launch gets no credit. The runtime floor stays at 4 GiB.

### Preflight and transfer

Verify both images, model and asset pins on both hosts. Check the
gateway registry, hosted response and idle state as for an in-place
reload. Run the commands from the coordinator directory on spark2.
These examples use the public listener. Set `next` to a verified, already
installed image with the same prepared weights as the running one. The
example goes from `mia14d` to `mia14c`. No second image exists yet for the
v1.5.2 weights.

```sh
cd ~/dsv41-1214/mia/keys/swap-fast.cxcaA5Wz/coordinator4
inv=$(systemctl --user show dsv41-1214-tensorfold -p InvocationID --value)
old=$(docker inspect -f '{{.Config.Image}}' dsv41-1214-exl3-tf)
next=tensorfold-dsv41:mia14c-16a6e151b7e8
python3 -B image_swap.py "$inv" "$old" "$next" --public --fast --check
python3 -B image_swap.py "$inv" "$old" "$next" --public --fast
```

The check sends both handles to the local relays and releases them
without changing the service. The second command checks idle again,
stops the unit, replaces only `IMAGE` and the prepared image identity
and starts the unit. Keep the command running until verification
finishes. Run under a transient user service when connected over SSH.

### Fast path

Use the matching [standby.py](standby.py), [handoff.py](handoff.py),
[reload.py](reload.py) and [image_swap.py](image_swap.py) together on
spark2. Both hosts must have the new image. Only the receiver needs
`tf.bank.standby=1`. Omit `--fast` from both commands for older
receivers such as `mia14b` or `bridge`, or to replace the vision runtime.
Keep all of the normal compatibility checks.

1. The coordinator opens one temporary SSH connection for recipe
   commands. The launcher probes both links and verifies the worker's
   bootstrap and container policy files. It starts both replacement
   containers in parallel under temporary names. Only the CPU wrappers
   run. They cannot start a second engine while waiting for the allocation.
2. The coordinator verifies the encoder's pinned base layers, image
   settings, read-only mounts, code timestamps and listener. The public
   idle check runs again. A cancelled rehearsal or a busy service releases
   both handles and removes the temporary containers without stopping the
   running pair.
3. The stop script keeps the encoder only for the recorded service
   invocation and exact container ID, for up to 60 seconds. The new
   launcher checks memory, starts both memory guards, verifies vision
   and promotes the waiting containers to the regular rank names.
4. Both relays wait for the new invocation and matching transfer ticket
   before checking the socket peers under their new names. Only then do
   the receivers get the handles. The coordinator checks that both
   imports succeeded and the same vision container is still available.

If the coordinator is interrupted, check the service, both ranks and any
temporary containers before retrying. Inspect `dsv41-1214-stage` in
`$XDG_RUNTIME_DIR` on spark2. Never remove a live coordinator's socket
or give a fresh launch memory credit by creating a marker manually.

### Verification and recovery

Each host uses a private Unix socket on the sessions mount. The
coordinator sends instructions over SSH. CUDA descriptors never cross
the network. Each relay checks the sending and receiving containers,
process IDs, rank, mount, image labels and matching transfer identity.
This requires trusted images and trusted host and Docker operators.
The receiver maps the same memory and verifies the original layout.
The relay releases its handle after transfer, cancellation or timeout
(120 seconds). Any later start needs the cold path.

Confirm `imported` and `dsv41 resident: reused` on **both** ranks, the
original layout digests, new Docker image IDs and zero service restarts.
Then check a real request, tools, vision, usage and streaming through
Grimoire. Inspect both logs if recovery is needed. The coordinator can
cold-start the previous image after a failed transfer if the unit and
files still match and no listener is up. If another invocation has
taken over or a listener exists, check its state before intervening.
Never edit the prepared weights to force a match.

## Measurements

The 2026-12-17 public swap from `mia14c-16a6e151b7e8` to
`mia14d-f17a7a3ade11` took **7.878 s from stop to health**. Both
images used the same inference binaries. Each Spark reused its
106,657,896,448-byte allocation and original layout. The vision
container, PID and start time stayed unchanged.

| Phase | Seconds |
| --- | ---: |
| Preflight, stage both receivers and recheck idle while serving | 9.174 |
| Stop the old ranks and verify removal | 2.718 |
| Start the unit, verify the guards and hand off both allocations | 1.290 |
| Recreate local engine state and reach health | 3.870 |
| Verify imports and finish cleanup | 1.117 |
| Full coordinator command | 18.169 |

A separate local probe sampled `/health` every 30 ms. The gap between
successful responses was 7.708 s. The earlier staged rollout to
`mia14c` took 9.343 s from stop to health. That version listed every
Docker container twice on the head. Both checks now filter by rank
name and retain the exact name comparison. These timings are single
observations. They exclude building and distributing images, the
external fallback check and any wait for active work to finish.

### Earlier full image swap

The cold migration to `bridge-d427db572128` took 186.77 s from the
start of the stop through health. Switching from the bridge to
`mia14b-ac2f1faec6ce` took **31.37 s** on the public listener from the
same starting point. Including handle transfer and the idle recheck,
it took 34.79 s. This was one live measurement with the images already
present. The unit restarted both ranks, the sidecar and the links.
Each new process reported `reused 106657896448 bytes, read-only` with
its original tensor layout. The initial image build, transfer to the
other host and gateway fallback checks were separate.

### Earlier same-image measurements

On the same pair, a fresh start of the original FP4 image took about
763 s from rank startup through calibration. Most of the time went into
reading and hashing the source checkpoint on each rank. With pinned
prepared weights the new image took 161 s on its first run, including
calibration. On the public launch with calibration cached, 135 s elapsed
from rank 0 spawn to the first successful health check. A reboot or uncoordinated
container replacement still needs a cold read. The one-time snapshot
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

Build both ARM executables from the [runtime tree](../README.md#rebuild-the-runtime-tree).
The wrapper sets the private `TF_DSV41_WEIGHT_BANK` only for its child process.

For host tests, apply [host-qa.patch](../host-qa.patch) to a separate copy
of the runtime tree. Include the upstream
`packaging/grafana/tensorfold-engine.json` from the pinned TensorFold commit.
In addition to the [FP4 host suites](../README.md#build-the-two-rank-engine)
run the following from the test tree.

```sh
zig build test-lanes-host test-dsv41-serve-host test-server-keepalive-host test-server-cpu -j2
```

Run `python3 -B check_owner.py` and `python3 -B check_handoff.py` here
on Linux with Python 3.11 or newer. These use local file descriptors
and need neither CUDA nor Docker.

Start from trusted prepared directories produced by the ordinary loader
on these exact Keys weights. Require each rank's log to show 44 files
read, no misses and no writes. Use the rank key in that log. Never
generate a new pin just to work around a mismatch.

### Prepared weights for Mia v1.5.2

Mia 0081 adds `moe.bias_vl` to 40 layers, so the engine looks for a new
prepared directory. [add_image_bias.py](add_image_bias.py) writes it from
the previous verified directory while the engine keeps serving. It checks
the SHA-256 of every copied tensor and reads the new one from the model.
Each rank needs 98 GiB free. The four files without the tensor are hard links.

| Rank | Previous key | New key |
| --- | --- | --- |
| 0 | `d746646d…` | `0c1da6e41415dea7f46fb3f728b00cd9f900c97c1626ef112ceac687c3421eb5` |
| 1 | `05a34500…` | `0398d6446e9a57436f54695e04e539607f889d83429640ac7bb934cae4e7771d` |

```sh
python3 -IB add_image_bias.py "$PREPARED/$OLD_KEY/rank$r" "$PREPARED/$NEW_KEY/rank$r" "$MODEL_DIR"
```

The keys depend on the engine source and the model. Recompute them if
either changes. The first start on these weights is a cold load, because
the running image holds the previous layout.

### Pin and build

1. Copy [pin.py](pin.py) to both hosts. Use a **new** image build
   directory on spark2 with this [Dockerfile](Dockerfile), [bank.py](bank.py),
   [handoff.py](handoff.py), [abi.sh](abi.sh), `pin.py` and the two new
   binaries. Set `TF_SOURCE` to the absolute root of the patched
   TensorFold build tree. Define `MODEL_DIR` as the verified
   Keys model tree and `SUMS` as `~/dsv41-1214/mia/keys/model.sha256`.
   The latter names the 41 edited or retained shards, relative to the
   model root. The following scan checks every shard and calculates the
   engine's aggregate pack digest once. It took 214 s on spark2.

   ```sh
   set -euC
   mkdir snapshot
   bash abi.sh "$TF_SOURCE" >snapshot/abi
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
   1a0b8a4f4183388ccffc9f81fbccb64e44338b86833face3368f824819f4f1e4  snapshot/rank0
   31213eec2e7a1e93de36bd15dcbaf182d81d6e6022828ed24df4de218bdd112f  snapshot/rank1
   47698f072ecba5bd6a501b82d33e8304f4a134a033b372725bb237ad9f3c9c58  snapshot/abi
   4f8a64dca8b0b2c63f1a4bd313ef5557497e0a5d183393f4145d5c1702b5caf6  tensorfold-dsv41
   88042e1066ebb8769ae3a335b543a348fa13fe11455d0df5bdcb99daae3d729e  tf-dsv41
   ```

4. Build from the verified local base. Choose a new tag for every
   change, including wrapper changes. Run with Bash.

   ```sh
   set -eu
   file_sha() { sha256sum "$1" | cut -d' ' -f1; }
   id=$(sha256sum Dockerfile tensorfold-dsv41 tf-dsv41 bank.py pin.py handoff.py \
       snapshot/{pack,rank0,rank1,abi} | sha256sum | cut -c1-12)
   image="tensorfold-dsv41:mia152-$id"
   snapshot=$(cd snapshot && sha256sum pack rank0 rank1 | sha256sum | cut -d' ' -f1)
   docker buildx build --network none --provenance=false --load \
     --build-arg SOURCE_DATE_EPOCH=0 --build-arg IDENT="$id" \
     --build-arg ABI="$(cat snapshot/abi)" --build-arg SNAPSHOT="$snapshot" \
     --build-arg PACING=1 --build-arg BINARY_SHA="$(file_sha tensorfold-dsv41)" \
     --build-arg WORKER_SHA="$(file_sha tf-dsv41)" -t "$image" .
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
the original layout digest, then rebuilds private runtime state. The
command line and read-only model, asset and Engram mounts must match.
In-place reloads also require an unchanged executable. For a
cross-image swap, the loader source fingerprint, snapshot, layout,
rank settings and AOT pins must match. Only the prefill and pacing
controls are exempt from the environment comparison. The KV cache, graphs and
connections belong to the new processes. The server reuses its measured
calibration table on disk.
