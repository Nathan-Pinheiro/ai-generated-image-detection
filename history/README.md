# History

Archived experiments, kept for the record. They are not part of the current
story and are not maintained.

| Notebook | Idea | Outcome |
|---|---|---|
| `anomaly.ipynb` | global autoencoder, real only | AUC 0.42, sign flips |
| `feature_space.ipynb` | one AE feature space + density models | ~0.58, generators inside real cloud |
| `patch_anomaly.ipynb` | patch autoencoder, along/off split | ~0.61 ceiling |
| `pretrained_anomaly.ipynb` | frozen DINOv2, real-only reference | 0.51–0.57 |
| `anomaly_methods.ipynb` | 12 classical one-class methods | ≤0.59 |
| `anomaly_tree.ipynb` | supervised forest on detector scores | 0.59 unseen |
| `htm_anomaly.ipynb` | row-by-row HTM surprise | direction flips, 0.38 mean |
| `htm_feature_integration.ipynb` | HTM + manifold split | 0.64 mean, 0.44 min |
| `demo.ipynb` | small CNN from scratch, 6×6 matrix | superseded by `0-baselines/` |
| `encoder_probe.ipynb` | frozen ResNet-18 + logistic probe | superseded by `3-frozen-foundation-model/` |
| `report/` | first LaTeX draft of the above | superseded |

The common conclusion: real-only anomaly detection saturates near AUC 0.6 on
this benchmark, and the sign of the anomaly depends on the generator.

Notebooks still run: they resolve `images/` from any sub-folder.
