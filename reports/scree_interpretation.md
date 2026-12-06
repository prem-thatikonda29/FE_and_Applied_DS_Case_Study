# Scree-plot interpretation

![Scree plots and cumulative explained variance](../figures/scree.png)

Left: eigenvalue (variance, in units of standardised features) against component number, first 50 components. Right: cumulative explained variance (%) against number of components.

| Features | Dimensions | PC1 eigenvalue | PC1 variance | First 10 | Components for 80% | 90% | 95% | Eigenvalues > 1 |
|---|---|---|---|---|---|---|---|---|
| HOG | 1764 | 87.6 | 5.0% | 19.6% | 218 | 345 | 453 | 345 |
| SIFT-BoVW | 200 | 11.9 | 5.9% | 16.3% | 128 | 157 | 175 | 77 |
| AlexNet | 4096 | 234.5 | 5.9% | 23.6% | 451 | 812 | 1185 | 661 |
| VGG-16 | 4096 | 391.2 | 9.6% | 31.8% | 374 | 770 | 1195 | 566 |
| ResNet-50 | 2048 | 429.8 | 21.0% | 52.4% | 71 | 166 | 340 | 181 |
| EfficientNet-B0 | 1280 | 214.2 | 16.7% | 43.3% | 161 | 351 | 551 | 168 |

## Interpretation

Every curve drops steeply over the first few components and then flattens into a long tail, with the visible bend somewhere within roughly the first 10 components. Cutting at that elbow would keep less than about half of the variance even in the most compact case (ResNet-50, 52.4% in 10 components), so we did not use the elbow as the cut-off. We kept enough components for 95% of the variance, fixed before comparing models. ResNet-50 concentrates its variance most strongly (340 of 2048 components for 95%), while AlexNet and VGG-16 spread it widely (about 1,190 of 4096). SIFT's cumulative curve is close to a straight line after the first few components, so PCA compresses it very little (175 of 200). The threshold is a convention: for clustering, 90% did slightly better than 95% for ResNet-50 (purity 0.337 against 0.319) and worse for EfficientNet-B0 (0.278 against 0.303). Explained variance measures how much of the feature variation is kept, not how useful it is for telling species apart.
