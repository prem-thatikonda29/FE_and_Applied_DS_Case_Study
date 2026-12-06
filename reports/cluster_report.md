# Cluster report

**Setup:** k-means, k = 12 (one per species), 10 restarts, on standardised features reduced to 95% variance. All 4,750 labelled images. Seed 42.

## Findings

| Features | Components | Silhouette | Purity | NMI | Purity over 5 seeds (mean ± sd) |
|---|---|---|---|---|---|
| HOG | 453 | 0.004 | 0.205 | 0.057 | 0.213 ± 0.008 |
| SIFT-BoVW | 175 | -0.035 | 0.181 | 0.056 | 0.179 ± 0.002 |
| AlexNet | 1185 | -0.003 | 0.269 | 0.180 | 0.259 ± 0.023 |
| VGG-16 | 1195 | 0.008 | 0.289 | 0.194 | 0.283 ± 0.012 |
| ResNet-50 | 340 | 0.063 | 0.319 | 0.234 | 0.324 ± 0.009 |
| EfficientNet-B0 | 551 | 0.054 | 0.303 | 0.216 | 0.283 ± 0.009 |

1. **Clustering is weak for every feature type.** The best silhouette is close to zero, so clusters overlap heavily. Putting everything in one cluster would give purity 0.138; the best result is about 0.32.
2. **CNN embeddings beat the handcrafted features** on purity and NMI.
3. **ResNet-50 gives the best purity and NMI**, also on average over five seeds. Silhouette between ResNet-50 and EfficientNet-B0 depends on the seed: ResNet-50 is higher at seed 42, EfficientNet-B0 on the five-seed mean (0.076 against 0.060).
4. **Few clusters correspond to a species.** In the EfficientNet-B0 clustering (chosen for this view because it had the best cross-validation accuracy), one cluster is 66 Maize images out of 67, and one is 73% Sugar beet. Most others have a majority species below 40%.

![Cluster composition](../figures/cluster_composition.png)
![Random images per cluster](../figures/cluster_samples.png)

## What the clusters follow

Looking at the sample images, clusters differ visibly in framing: some contain tight close-ups with large pebbles, others wide views with tray edges and barcode strips. The median original image width per cluster ranges from 83 to 1,047 pixels (`results/cluster_summary.csv`).

## What PC1 captures

![PC1 extremes, EfficientNet-B0](../figures/pc1_extremes_EfficientNet-B0.png)
![PC1 extremes, ResNet-50](../figures/pc1_extremes_ResNet-50.png)

For all four CNNs, one end of PC1 holds close-ups and the other holds wide views showing the tray and barcode strip. The sign differs between models, which is arbitrary in PCA.

| Features | Spearman correlation of PC1 with original image width | Share of PC1 variance explained by species |
|---|---|---|
| HOG | 0.13 | 0.08 |
| SIFT-BoVW | 0.57 | 0.14 |
| AlexNet | -0.84 | 0.19 |
| VGG-16 | -0.87 | 0.16 |
| ResNet-50 | -0.57 | 0.16 |
| EfficientNet-B0 | 0.64 | 0.12 |

![PC1 against original width](../figures/pc1_vs_width.png)

**Conclusion:** in the CNN embeddings PC1 mainly reflects **image framing and scale**: how large a region the original crop covered, and so how much tray and background appear and how enlarged the image is after resizing. Species explains only 12 to 19% of PC1. A larger crop may go with a larger or older plant, but the dataset has no growth-stage labels, so we cannot claim that PC1 measures growth stage. For HOG, the width correlation is weak and we do not claim an interpretation.

## Follow-up: removing the framing effect

Since PC1 follows framing, we removed leading components and clustered again. The number removed was not tuned; every value tried is shown (purity, mean over five seeds).

| Features | None removed | 1 | 2 | 5 |
|---|---|---|---|---|
| AlexNet | 0.259 | 0.246 | 0.272 | 0.237 |
| VGG-16 | 0.283 | 0.291 | 0.300 | 0.277 |
| ResNet-50 | 0.324 | 0.363 | 0.361 | 0.260 |
| EfficientNet-B0 | 0.283 | 0.325 | 0.410 | 0.258 |

Removing one or two components clearly helped ResNet-50 and EfficientNet-B0 (EfficientNet-B0 at seed 42 with two removed: purity 0.428, NMI 0.361, against 0.303 and 0.216). AlexNet and VGG-16 changed little. Removing five hurt, so those components also carry species information. Silhouette fell in all four ResNet-50 and EfficientNet-B0 cases with one or two removed, so the clusters agree better with species without being better separated. Because the best value is only known after looking at the labels, these are not our main results.

Clustering within three groups of similar original width (`results/width_group_clustering.csv`) gave purity of up to 0.46 among the largest crops (ResNet-50, against 0.17 for the largest species in that group). These groups are smaller and differ in species mix, so they are not directly comparable with the full-data figures.

## Growth stages

The dataset provides no growth-stage labels, and the clusters appear to be strongly influenced by framing. We therefore do **not** claim to have recovered growth stages. Doing so needs stage labels or a time series of the same plants.

## Trade-offs considered

| Choice | Alternative tried | Effect |
|---|---|---|
| Standardise before PCA | Centre only | For the CNNs, centring alone raised silhouette and mostly purity with fewer components (ResNet-50: 0.094 and 0.340 with 171 components) |
| 95% variance | 2, 10, 50 components, 90% | Two components give much higher silhouette (about 0.37 to 0.40) but lower purity: compact clusters are not necessarily species clusters |
| Remove leading components | 1, 2, 5 | Helps ResNet-50 and EfficientNet-B0 at 1 and 2, hurts at 5 |
| k = 12 | not varied | Fixed to the species count so that purity is comparable |

Standardising against centring only was set up as a planned comparison. We kept the configuration chosen in advance as the main result and report the better-scoring variants openly, since picking settings by purity would use the labels to tune an unsupervised method. Full table: `results/sensitivity.csv`.
