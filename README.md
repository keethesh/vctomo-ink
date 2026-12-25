# Do the December 2026 reconstructions make ink easier to read?

**On PHerc. 1447, yes, a little, with no retraining.** Two public 9 µm ink models read the same human-labelled papyrus better on the
new `vctomo` reconstruction than on the original volume. The brand-new 8.14 µm / 99 keV scan of the same scroll did not help.

![Both models on the old and the new volume, next to the human labels](figure.png)

*One 6.6 mm crop per window, placed where the labels cover most papyrus, not by looking at a prediction. The third row is not legible on either volume.*

## Result

Mean AUC against human ink labels over four windows of w058 and w060. Neither model was trained on PHerc. 1447, according to their author.
Intervals are paired 95% block bootstraps (256 px blocks, resampled within each window).

| Model | Original volume | `vctomo` | Gain | Windows improved |
|---|---|---|---|---|
| Reader v3 | 0.827 | 0.839 | +0.012 [0.001, 0.022] | 3 of 4 |
| Reader v4 | 0.805 | 0.825 | +0.020 [0.008, 0.032] | 4 of 4 |
| Reader v3 with `--tta-mirror` | 0.838 | 0.844 | +0.005 [-0.004, 0.014] | 3 of 4 |

**Suggested setting:** read `vctomo` where it exists, and add `--tta-mirror`. For Reader v3 the two together give 0.827 → 0.844
(+0.017 [0.005, 0.029]), and all four windows improve.

## Checks

- **Not smoothing.** Blurring raises AUC on these labels, so both sides were blurred equally (sigma 4 to 24 px). The gain stays or grows.
- **Same papyrus, same sampling.** Every volume is sampled at the same surface points, 28 layers at 8.64 µm steps. The labels were
  drawn on the original volume, which should favour it.
- **Layer order.** Reversed layers score 0.40 to 0.54.

## What did not work

- **The 8.14 µm / 99 keV scan:** 0.819 for Reader v3 against 0.827 on the original volume; no window differs clearly.
- **Averaging ink maps from two scans:** no better than the best single scan with mirroring (-0.001 [-0.007, 0.004]).
- **Unread scrolls:** Reader v3 on 37 public patches (PHerc. 0813, 1203, 0191, 0125, 0257) on their `vctomo` volumes showed no letters. Maps in `patch_maps/`, both layer orders.

## Limits

- One scroll and two neighbouring windings. The two models share an author and training data, so they are not independent.
- On PHerc. 0172, a different scan type, others found no gain from `vctomo`
  ([villa #3026](https://github.com/ScrollPrize/villa/pull/3026), [scan-noise study](https://github.com/AndreasHad04/herculaneum-scan-noise)).
  Those labels came from models; these came from people.
- The visible change is modest. A higher AUC does not by itself make a line readable.

## Reproduce

`pip install -r requirements.txt`, install villa's `vesuvius`, then `./run.sh`. The ink maps used here are in `maps/`.
`./read_patches.sh` (after `./run.sh`) redoes the 37 patches from unread scrolls, about 63 cm².

## Credits

Surfaces and labels: [Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces). Models: Domenico Russo.
Volume transforms: [scroll-relink](https://github.com/milosontheGIT/scroll-relink). Sampler: [vctomo-align](https://github.com/AndreasHad04/vctomo-align).
Patches: [Jack and Andrew Gilman](https://github.com/Ahggggg/first-letters-clean-sheets). Scans: Vesuvius Challenge.
Code MIT; ink maps and figure CC BY-NC 4.0, like the scans. Prepared with an AI assistant.
