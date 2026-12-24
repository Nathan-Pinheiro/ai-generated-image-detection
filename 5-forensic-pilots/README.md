# 5 - Forensic pilots (exploratory)

Quick CPU pilots, written by Claude on 2026-12-22. Same folds, images and AUC as notebooks 0-4.
Linear models only, one seed, no tuning. The best fusion was picked among 6 on the held-out
generators, so treat 0.838 as slightly optimistic.

Needs `numpy pillow opencv-python` and the CLIP cache of notebook 3. Run in order, from this folder:

| Script | What it does | Time on 4 cores |
|---|---|---|
| `features.py` | co-occurrence (1014-d) and radial-spectrum (49-d) features at 224 and 128 px | 95 s |
| `pseudo_fakes.py` | fakes made from real training photos only (resample / nearest+conv / smoothing) | 35 s |
| `random_provenance.py` | every image, real and fake, gets a random resize history | 55 s |
| `p1_forensic_features.py` | 224 px vs 128 px input, k = 1, 3, 5 | 55 s |
| `p2_shortcut_checks.py` | real-vs-real null test, spectrum gap per generator, real-only detectors | 20 s |
| `p3_fusion.py` | false positives on resized real photos; fusion with CLIP | 35 s |
| `p4_mixed_conditions_sets_fewshot.py` | mixed-condition AUC, bootstrap, set-level, few-shot (run p3 first) | 60 s |
| `p5_random_provenance.py` | does the gain survive when resize history is uninformative? | 45 s |
| `p6_generators_vs_size.py` | number of generators at a fixed training-set size | 60 s |

Main numbers, AUC on the held-out generator (k = 5):

| Detector | Original images | Random resize history |
|---|---|---|
| Spectrum, supervised | 0.742 | 0.631 |
| Spectrum, real photos + pseudo-fakes only | 0.762 | 0.659 |
| Co-occurrence Mahalanobis, real photos only | 0.753 | 0.653 |
| CLIP linear head (`plain`) | 0.789 | not tested |
| CLIP + pseudo-fake spectrum + Mahalanobis | 0.838 | not tested |

## One tiny network per image (p7)

`tiny_network_per_image.py original`, then `tiny_network_per_image.py random` (about 90 s each), then
`p7_tiny_network.py` (needs only these two files and the CLIP cache). A 313-weight network learns to
predict each pixel from its 24 neighbours, separately for every image, always from the same initial
weights. Features: the learning curve (7 numbers) and the final weights.

Held-out AUC, k = 5: curve 0.745, curve + weights 0.753, CLIP 0.789, CLIP + tiny network 0.833.
With a random resize history for every image: curve 0.600, curve + weights 0.637.
Close prior work: Deep Image Fingerprint (WACV 2024), Forensic Self-Descriptions (CVPR 2025).

## Can the tiny networks be made robust to resizing? (p8, p9)

Needs gcc (on Windows use WSL): `gcc -O3 -march=native -ffast-math -shared -fPIC tiny.c -o tiny.so -lm`.
Then `tiny_views.py SEED PART` for SEED -1 and 0, PART 0-2, and `tiny_views.py SEED PART train` for
SEED 1 and 2 (about 2 min per part), then `p8_resize_robust.py` and `p9_clip_damaged.py`.

Held-out AUC, k = 5, random resize history on every image. FPR = real photos flagged after a random
resize, with the threshold set to 20 % on original real photos.

| Tiny-network version | AUC | FPR |
|---|---|---|
| Curve, 224 px | 0.596 | 0.95 |
| Curve, all images shrunk to 80 px | 0.642 | 0.50 |
| Colour prediction, 3 sizes | 0.641 | 0.42 |
| Everything, 3 histories per training image | 0.655 | 0.37 |

On identical damaged images (resize, blur, JPEG): CLIP head trained on originals 0.631, trained on
damaged copies 0.745, tiny network 0.617, CLIP + tiny 0.732.
