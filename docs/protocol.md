# Protocol

This file defines the protocol we followed during this project.

## Data

Six generators from the GenImage dataset. Each generator has 400 real + 400 fake training images and 150 real + 150 fake test images.

## Training

### Score

We use AUC as the training score. Training stops when the AUC on the test set stops rising.

### Cross-validation

Each model is trained on 1, 3 and 5 generators; the remaining generators are unseen.

### Evaluation

Each model is tested on _seen_/_unseen_ generators and _original_/_resized_ images (128 → 64 → 128).

This shows how the model behaves on seen compared to unseen generators, and on original compared to resized images.
