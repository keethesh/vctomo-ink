#!/bin/sh
# Re-read the 37 public patches on unread scrolls with Reader v3. Run ./run.sh first (it fetches the model and helpers).
set -e
cd "$(dirname "$0")"; PY=${PY:-python3}
if [ ! -d clean ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/Ahggggg/first-letters-clean-sheets clean
  git -C clean sparse-checkout set data/PHerc0813 data/PHerc1203 data/PHerc0191 data/PHerc0125 data/PHerc0257
  git -C clean checkout -q 978e8d5e2e26eb195dd848c57a32830e875435a3
fi
$PY read_patches.py
mkdir -p patch_maps
for z in reread/*.zarr; do n=$(basename $z .zarr)
  $PY -m vesuvius.ink_detection.inference.infer $z reader-v3.pth patch_maps/$n.tif --overlap 0.5 --blend-mode hann --tta-mirror --direction both --no-compile --num-workers 2
done
