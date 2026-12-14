# Improvements tested

Rule: promote only if no cell is worse than -0.01 AUC across k=1/3/5 and the four cells.

| Family | Candidate | Reference | mean delta | worst delta | Kept |
|---|---|---|---|---|---|
| anomaly_rf | rf@clip | rf | +0.223 | +0.131 (1/unseen/resized) | yes |
| anomaly_rf | rf@dino | rf | +0.164 | +0.077 (1/unseen/resized) | yes |
| anomaly_rf | rf@resnet | rf | +0.155 | +0.072 (1/seen/resized) | yes |
| anomaly_rf | rf@anomaly | rf | +0.094 | -0.106 (5/seen/resized) | no |
| autoencoder | ae_joint_mix | ae | +0.173 | +0.086 (1/unseen/original) | yes |
| autoencoder | ae_joint_mixaug | ae | +0.157 | +0.061 (1/unseen/original) | yes |
| autoencoder | ae_joint_mixaug | ae_resized | +0.126 | +0.040 (1/unseen/resized) | yes |
| autoencoder | ae_joint_mix | ae_resized | +0.114 | +0.038 (1/unseen/resized) | yes |
| autoencoder | ae_aug | ae | +0.005 | -0.006 (3/seen/original) | yes |
| autoencoder | ae_aug_resized | ae_resized | +0.005 | -0.006 (3/unseen/resized) | yes |
| autoencoder | ae_aug_adapted | ae_adapted | +0.003 | -0.014 (3/unseen/resized) | no |
| autoencoder_vit | vit_hybrid | ae_joint_mix | -0.010 | -0.023 (1/unseen/original) | no |
| autoencoder_frozen | ae_frozen | ae_joint_mix | -0.040 | -0.115 (3/seen/original) | no |
| baseline | mixed | baseline | +0.030 | -0.044 (5/seen/original) | no |
| baseline | aug | baseline | +0.020 | -0.065 (5/seen/original) | no |
| baseline | tta | baseline | -0.007 | -0.045 (5/unseen/resized) | no |
| oneclass | maha@anomaly | maha | +0.139 | +0.108 (3/unseen/resized) | yes |
| oneclass | maha@dino | maha | -0.001 | -0.008 (1/unseen/resized) | yes |
| oneclass | maha@clip | maha | -0.006 | -0.039 (3/seen/original) | no |
| oneclass | maha@resnet | maha | -0.041 | -0.064 (1/unseen/original) | no |
| probe | logreg_mixed@clip | baseline | +0.142 | +0.034 (3/seen/original) | yes |
| probe | logreg@clip | baseline | +0.111 | +0.052 (3/seen/original) | yes |
| probe | logreg_mixed@dino | baseline | +0.085 | -0.029 (3/seen/original) | no |
| probe | logreg@dino | baseline | +0.084 | -0.028 (3/seen/original) | no |
| probe | logreg_mixed@anomaly | baseline | +0.033 | -0.037 (5/unseen/original) | no |
| probe | logreg@resnet | baseline | +0.026 | -0.087 (3/seen/original) | no |
| probe | logreg_mixed@resnet | baseline | +0.026 | -0.112 (3/seen/original) | no |
| probe | logreg@anomaly | baseline | +0.022 | -0.020 (3/unseen/resized) | no |
| vae_scalar | vae_neg | recon | +0.131 | +0.093 (5/unseen/resized) | yes |
| vae_scalar | vae_pos | recon | -0.197 | -0.225 (1/seen/original) | no |
| vae_scalar_maha | vae_neg | maha | +0.155 | +0.125 (1/seen/resized) | yes |
| vae_scalar_maha | vae_pos | maha | -0.173 | -0.203 (1/seen/original) | no |
