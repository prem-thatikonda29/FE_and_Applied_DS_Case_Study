# Plant Phenotyping with CNN Embeddings and PCA

**Case Study 12: Feature Engineering & MLOps and Computer Vision**

## 1. Problem and objective

Measuring plant growth by hand is slow and subjective. This study asks whether features taken from pretrained convolutional networks, compressed with principal component analysis (PCA), give a compact and interpretable view of seedling images. It addresses two questions: what the first principal component captures, and whether a bigger backbone gives better embeddings. The required measures are silhouette score, cluster purity and explained variance. Accuracy, parameter count and compute cost are added to compare backbones.

## 2. Data

We used the labelled training folder of the Kaggle Plant Seedlings Classification dataset, originating from Aarhus University: 4,750 images of 12 species. The classes are imbalanced, from 221 images (Maize, Common wheat) to 654 (Loose Silky-bent). Image widths range from 49 to 3,991 pixels, with a median of 266. The dataset has species labels but no growth-stage labels. All label-based results are therefore measured against species, and we do not invent stage labels.

## 3. Method

Every feature type goes through the same pipeline: extract features, standardise, apply PCA, then cluster and classify.

**Handcrafted features.** Histogram of Oriented Gradients (HOG) summarises edge directions in a 128x128 grayscale image, giving 1,764 values. SIFT detects keypoints and describes each with 128 numbers. Because the number of keypoints varies, k-means on training descriptors builds a vocabulary of 200 visual words, and each image becomes a histogram of those words.

**CNN embeddings.** We used AlexNet, VGG-16, ResNet-50 and EfficientNet-B0 with ImageNet weights. We removed the final classification layer and recorded the activations feeding it. No network weights were trained. This is transfer learning in its frozen feature-extractor form: convolutional filters learned on natural images are reused for a new task.

**PCA.** Features were standardised and decomposed by singular value decomposition. Each eigenvalue is the variance along one component. We kept enough components for 95% of total variance, a threshold fixed in advance.

**Clustering.** K-means with 12 clusters and 10 restarts. We report silhouette, purity and normalised mutual information (NMI).

**Classification.** Logistic regression on the PCA scores, using a stratified 80/20 split. Scaler and PCA were fitted on training data only, and regularisation strength was chosen by three-fold cross-validation within the training set.

**Reproducibility.** The pipeline is a single notebook with a fixed random seed, pinned package versions and cached features. Re-runs from an empty cache reproduced the PCA, clustering and single-split accuracy tables exactly. Timings varied.

**Robustness checks.** We added five-fold cross-validation, folds that keep near-duplicate photographs together, clustering with leading components removed, and CPU timing in ONNX Runtime.

## 4. Results

| Features | Components (95%) | Silhouette | Purity | Test accuracy | Parameters (M) | GMACs |
|---|---|---|---|---|---|---|
| HOG | 453 | 0.004 | 0.205 | 41.3% | - | - |
| SIFT | 175 | -0.035 | 0.181 | 18.5% | - | - |
| AlexNet | 1185 | -0.003 | 0.269 | 79.7% | 61.1 | 0.71 |
| VGG-16 | 1195 | 0.008 | 0.289 | 78.5% | 138.4 | 15.47 |
| ResNet-50 | 340 | 0.063 | 0.319 | 87.2% | 25.6 | 4.11 |
| EfficientNet-B0 | 551 | 0.054 | 0.303 | 88.1% | 5.3 | 0.40 |

### 4.1 Explained variance

All scree plots fall steeply and then flatten into a long tail. ResNet-50 is the most compact: its first component holds 21.0% of the variance, ten components hold 52.4%, and 340 components reach 95%. EfficientNet-B0 needs 551, while AlexNet and VGG-16 need about 1,190. SIFT hardly compresses, needing 175 of its 200 dimensions. An elbow-based cut would discard around half or more of the variance, so we used the 95% rule instead.

![Scree plots](../figures/scree.png)

### 4.2 What the first principal component captures

For the CNN embeddings, the images at one end of PC1 are tight close-ups with large pebbles, and those at the other end are wide views showing tray edges and barcode strips. To test this visual impression, we rank-correlated PC1 with each file's original pixel width. The magnitude was 0.87 for VGG-16, 0.84 for AlexNet, 0.64 for EfficientNet-B0 and 0.57 for ResNet-50. Species identity explained only 12 to 19% of PC1 variance. We conclude that PC1 mainly reflects image framing and scale rather than species. Crop size may be related to plant size, but without stage labels we cannot say that PC1 measures growth.

![PC1 extremes](../figures/pc1_extremes_VGG-16.png)

This matters in practice. The direction of greatest variation is not automatically the most useful one: a model deployed with a different camera distance could behave quite differently.

### 4.3 Clustering

Clusters overlap heavily: no silhouette exceeds 0.07 in the main configuration. CNN embeddings still beat the handcrafted features, with ResNet-50 reaching the highest purity (0.319, against 0.138 for a single cluster). Some clusters are meaningful, such as one containing 66 Maize images out of 67, but most are mixed, and several appear to group images by framing. We therefore do not claim to have recovered species or growth stages without supervision.

Removing the framing effect helps some models. Dropping the first two components raised EfficientNet-B0's five-seed purity from 0.28 to 0.41, and dropping one raised ResNet-50's from 0.32 to 0.36. AlexNet and VGG-16 changed little, and dropping five hurt all four. Since the best number is known only after consulting labels, this is supporting evidence about framing, not a headline result.

Sensitivity tests show that other choices matter too. Two components raise silhouette to about 0.4 for the CNNs but lower purity. Centring without standardising improved CNN silhouette and mostly purity with fewer components; ResNet-50 reached 0.094 and 0.340. We kept the pre-chosen configuration as the main result rather than selecting settings with the labels.

### 4.4 Classification and backbone comparison

The same embeddings that cluster poorly classify well: 88.1% for EfficientNet-B0 and 87.2% for ResNet-50, against 13.8% for always predicting the largest class. Species information is present, but it is not the dominant structure of the space; a classifier can find the relevant directions using labels, while k-means weighs all retained variance. Using all features instead of PCA scores raised accuracy by about one point for the CNNs, so PCA gave large compression at a small cost.

Five-fold cross-validation gave the same broad picture: EfficientNet-B0 87.6% (standard deviation 0.5), ResNet-50 86.3% (1.1), AlexNet 78.6% and VGG-16 78.4%. Keeping closely matching photographs in the same fold changed CNN accuracy by less than one point. A much looser rule lowered it by 2 to 5 points but merged 2,014 images into one group, so it is not a reliable leakage estimate.

**Does a bigger backbone give better embeddings?** Not here. VGG-16, with about 26 times the parameters and 39 times the operations of EfficientNet-B0, was about ten points less accurate. On the original split, EfficientNet-B0 and ResNet-50 were statistically indistinguishable (McNemar p = 0.48); across folds EfficientNet-B0 was slightly ahead. Architecture mattered more than size in this comparison, although these models differ in several ways at once, so size is not isolated.

Theoretical cost did not predict speed by itself. In PyTorch on four CPU threads, EfficientNet-B0 took 118 ms per image against 26 ms for ResNet-50. In ONNX Runtime, with matching outputs, it took 9.5 ms against 31 ms. The runtime matters as much as the network.

Most errors are understandable. For EfficientNet-B0, confusion between Black-grass and Loose Silky-bent, two similar thin grasses, accounts for 40 of about 113 test errors.

## 5. Trade-offs and recommendation

EfficientNet-B0 is our recommended backbone for its accuracy, very small size and speed in a suitable runtime. ResNet-50 is the better choice if clustering quality in the main configuration or compactness after PCA matters more. The handcrafted features are cheap and transparent but not competitive here.

## 6. Limitations

1. No growth-stage labels, so the growth-stage part of the problem cannot be evaluated.
2. PC1 and apparently the clusters are strongly affected by framing, a possible shortcut that may also help the classifier.
3. ImageNet features are not specialised for plants, and no fine-tuning was done.
4. Images come from a controlled setup; field performance is unknown.
5. There are no plant IDs, so photographs of the same plant could still fall on both sides of a split.
6. Resizing to a square distorts non-square images.
7. K-means assumes compact, similarly shaped clusters.

## 7. Deployment constraints

A field system must work within limited compute, memory and power, often without a network connection. Camera distance, lighting and soil must be controlled or represented in training data. Speed must be measured on the actual device. Inputs and predictions should be monitored for drift, and the preprocessing, PCA and classifier must be versioned together with the backbone.

## 8. Future scope

Fine-tune the best backbone; remove the background or standardise camera distance, then repeat the PC1 and cluster analysis; collect repeated, dated images of the same plants to obtain real growth stages; split by plant or tray; compare sizes within one model family; and test plant-specific or self-supervised features.

## 9. Link between the two subjects

Computer vision supplies the representations: handcrafted descriptors, convolutional networks and transfer learning. Feature engineering and MLOps examine them: PCA shows what dominates a representation, the metrics test what it can do, and a reproducible pipeline makes the claims checkable. The PC1 finding shows why both are needed: an accurate model can still rest on a feature space dominated by how the picture was taken.

## References

- Giselsson et al., "A Public Image Database for Benchmark of Plant Seedling Classification Algorithms", 2017.
- Krizhevsky, Sutskever and Hinton, AlexNet, 2012.
- Simonyan and Zisserman, VGG, 2015.
- He et al., Deep Residual Learning, 2016.
- Tan and Le, EfficientNet, 2019.
- Dalal and Triggs, Histograms of Oriented Gradients, 2005.
- Lowe, SIFT, 2004.
