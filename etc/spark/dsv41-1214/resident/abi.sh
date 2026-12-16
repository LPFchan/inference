#!/bin/bash
# Use the exact same loader, preparation and in-place conversion sources for a warm transfer.
set -euo pipefail
cd "$1/zig/src/families/deepseek_v41"
sha256sum weight_bank.zig cuda_weights.zig cuda_model.zig sealed_images.zig prepared.zig | sha256sum | cut -d' ' -f1
