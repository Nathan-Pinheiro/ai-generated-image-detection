# Protocol

This file define the protocol we followed during this project

## Data

6 differents generators (400 training and 150 test images per generators) from the GenImage dataset.

## Training

### The score :

For the training, we used AUC as a score. Each training will stop when a test dataset stop having its score rising.

### The cross validation protocol :

Each time we test a model, we test it using 1, 3 and 5 generator, the remaining generators being unseen.

### The validation and metrics :

Each model is tested on _seen_/_unseen_ generators and _original_/_downscaled_ images (128 → 64 → 128).

This protocol allow having a true view of how the model behave with seen compared to unseen and original compared to downscaled.