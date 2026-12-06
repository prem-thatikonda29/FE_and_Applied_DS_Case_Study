# Evaluation report

## Results against the required measures

| Features | Components | Explained variance | Silhouette | Purity | Test accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| HOG | 453 | 95.0% | 0.004 | 0.205 | 41.3% | 0.356 |
| SIFT-BoVW | 175 | 95.2% | -0.035 | 0.181 | 18.5% | 0.148 |
| AlexNet | 1185 | 95.0% | -0.003 | 0.269 | 79.7% | 0.778 |
| VGG-16 | 1195 | 95.0% | 0.008 | 0.289 | 78.5% | 0.771 |
| ResNet-50 | 340 | 95.0% | 0.063 | 0.319 | 87.2% | 0.857 |
| EfficientNet-B0 | 551 | 95.0% | 0.054 | 0.303 | 88.1% | 0.873 |

Explained variance, silhouette and purity use all images. Accuracy and macro-F1 come from logistic regression on a stratified 80/20 split (950 test images), with its own PCA fitted on the training images, so component counts there differ slightly.

## Cost

| Model | Parameters (M) | GMACs per image | Embedding size | ms/image, Apple GPU, batch 32 | ms/image, PyTorch CPU, default threads | ms/image, PyTorch CPU, 1 thread |
|---|---|---|---|---|---|---|
| AlexNet | 61.1 | 0.71 | 4096 | 1.1 | 12 | 14 |
| VGG-16 | 138.4 | 15.47 | 4096 | 15.9 | 113 | 129 |
| ResNet-50 | 25.6 | 4.11 | 2048 | 9.3 | 28 | 32 |
| EfficientNet-B0 | 5.3 | 0.40 | 1280 | 7.3 | 159 | 69 |

Parameters and GMACs are for the full network including its original classifier; timings are for the feature extractor. Timings come from one laptop (Apple M2, 8 GB) and vary noticeably between runs: EfficientNet-B0 on the GPU measured 3.8 ms in an earlier run and 7.3 ms in this one. Read them as rough.

### CPU speed in a second runtime

EfficientNet-B0 needs the fewest operations but was the slowest or second slowest in PyTorch on the CPU. We exported the feature extractors to ONNX and timed them in ONNX Runtime; outputs differed from PyTorch by less than 0.00001.

| Model | PyTorch, 1 thread | ONNX Runtime, 1 thread | PyTorch, 4 threads | ONNX Runtime, 4 threads |
|---|---|---|---|---|
| AlexNet | 11 | 19 | 9 | 9 |
| VGG-16 | 105 | 329 | 77 | 104 |
| ResNet-50 | 32 | 93 | 26 | 31 |
| EfficientNet-B0 | 46 | 23 | 118 | 9.5 |

(milliseconds per image). EfficientNet-B0's slowness is therefore specific to the PyTorch CPU build used here, not to the model. Speed depends on the runtime as much as on the network, and neither runtime wins for every model.

![Cost against quality](../figures/cost_vs_quality.png)

## Does a bigger backbone give better embeddings?

**No, not for these four models.** VGG-16 has about 26 times the parameters and 39 times the operations of EfficientNet-B0, and scores lower on accuracy (78.5% against 88.1%), purity and silhouette. EfficientNet-B0 and ResNet-50 are effectively tied on accuracy: of the images where only one was correct, EfficientNet-B0 won 69 and ResNet-50 won 60 (exact McNemar p = 0.48). ResNet-50 is somewhat ahead on purity. The four models also differ in architecture and design era, so this is not a test of size alone.

**Recommendation:** EfficientNet-B0. It is the smallest, is at least as accurate as the others, and in ONNX Runtime on four CPU threads (9.5 ms) it was about three times faster than ResNet-50 (31 ms). In PyTorch on the CPU the order reverses, so choose and measure the runtime on the target device.

## Robustness checks

### Five-fold cross-validation

| Features | Accuracy, mean ± sd | Macro-F1, mean ± sd |
|---|---|---|
| HOG | 37.7% ± 1.9 | 0.333 ± 0.020 |
| SIFT-BoVW | 18.9% ± 1.0 | 0.138 ± 0.030 |
| AlexNet | 78.6% ± 0.9 | 0.760 ± 0.014 |
| VGG-16 | 78.4% ± 1.2 | 0.765 ± 0.009 |
| ResNet-50 | 86.3% ± 1.1 | 0.851 ± 0.015 |
| EfficientNet-B0 | 87.6% ± 0.5 | 0.864 ± 0.004 |

The broad ranking from the single split holds. EfficientNet-B0 beat ResNet-50 in four of five folds, by 1.3 points on average. AlexNet and VGG-16 are indistinguishable.

### Near-duplicate photographs

Some plants were photographed more than once ([examples](../figures/near_duplicates.png)). Folds were rebuilt so that linked images stay together, with the regularisation strength held fixed.

| Linking rule | AlexNet | VGG-16 | ResNet-50 | EfficientNet-B0 | Images in shared groups | Largest group |
|---|---|---|---|---|---|---|
| None | 78.8% | 78.1% | 86.2% | 87.7% | 0 | 1 |
| Strict (0.90) | 78.1% | 77.8% | 86.2% | 87.8% | 353 | 100 |
| Aggressive (0.80) | 73.5% | 75.1% | 84.1% | 84.7% | 2637 | 2014 |

Keeping the closest matches together changed accuracy by less than one point. The aggressive rule lowered it by about 2 to 5 points, but it chains 2,014 images into one group, which cannot be one plant, so it is a stress test and not a leakage estimate. Without plant IDs, leakage cannot be ruled out.

## Errors

![Confusion matrix](../figures/confusion.png)

For EfficientNet-B0, confusion between Black-grass and Loose Silky-bent accounts for 40 of the roughly 113 test errors. Both are thin-leaved grasses that look alike as seedlings.

## Design choices

| Choice | Reason |
|---|---|
| Frozen ImageNet backbones | Tests the features as they come, and runs on a laptop |
| `IMAGENET1K_V1` weights for all | Same source and generation of weights |
| Resize to 224x224 without cropping | Keeps leaves at the image edge; it does distort non-square images |
| HOG at 128x128 | Fixed-length vector of manageable size |
| SIFT at 256x256, 200 words | Fixed-length vector from a variable number of keypoints; vocabulary fitted on training images only |
| Standardise, then PCA by full SVD | Equal weight per feature; exact decomposition |
| 95% variance | Common convention, fixed in advance, with alternatives reported |
| k-means, k = 12 | Simple, and matches the species count |
| Purity and NMI | Purity is required; NMI is a stricter companion |
| Logistic regression, C by 3-fold cross-validation | Simple measure of how linearly separable the species are; test split not used for tuning |
| Seed 42 | Repeatability; re-runs from an empty cache reproduced the clustering, single-split accuracy and PCA tables exactly |

Note on the SIFT clustering: its vocabulary was built from the training images and then applied to all images.
