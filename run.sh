#!/bin/sh
# Reproduce everything: ./run.sh   (needs villa's vesuvius package in $PY, roughly 1.5 h on an Apple M5; about 1 GB of downloads plus CT chunks)
set -e
cd "$(dirname "$0")"; PY=${PY:-python3}; I="$PY -m vesuvius.ink_detection.inference.infer"
[ -d scroll-relink ] || git clone -q --depth 1 https://github.com/milosontheGIT/scroll-relink
for f in check.py align.py pair.py; do [ -f $f ] || curl -fsSL https://raw.githubusercontent.com/AndreasHad04/vctomo-align/main/$f -o $f; done
H=https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main
for w in w058 w060; do for f in labels/inklabels.png labels/mask.png tifxyz/x.tif tifxyz/y.tif tifxyz/z.tif; do
  mkdir -p yn/$w/$(dirname $f); [ -f yn/$w/$f ] || curl -fsSL $H/$w/$f -o yn/$w/$f; done; done
for r in 3 4; do [ -f reader-v$r.pth ] || curl -fsSL https://huggingface.co/domenicor046/reader-v$r/resolve/main/reader-v$r.pth -o reader-v$r.pth; done
# villa main refuses Reader v4's stored training loss (villa PR #2802); inference never uses it, so borrow Reader v3's
$PY -c "import torch;a,b=(torch.load(f'reader-v{i}.pth',map_location='cpu',weights_only=False) for i in(3,4));b['config']['loss']=a['config']['loss'];torch.save(b,'reader-v4-infer.pth')"
$PY render_and_score.py render
O="--overlap 0.5 --blend-mode hann --no-compile --num-workers 2"
for n in w058a w058b w060a w060b; do for v in old vctomo new99; do
  $I render/$n-$v.zarr reader-v3.pth maps/$n-$v-rv3.tif $O --direction both
  $I render/$n-$v.zarr reader-v3.pth maps/$n-$v-tta.tif $O --tta-mirror
  [ $v = new99 ] || $I render/$n-$v.zarr reader-v4-infer.pth maps/$n-$v-rv4.tif $O --direction both
done; done
$PY render_and_score.py score rv3; $PY render_and_score.py score rv4; $PY smoothing_control.py
