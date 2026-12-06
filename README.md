# FE & Applied DS Case Study: Plant Phenotyping with CNN Embeddings and PCA

Case Study 12. Features are extracted from seedling images with HOG, SIFT and four frozen ImageNet CNNs (AlexNet, VGG-16, ResNet-50, EfficientNet-B0), reduced with PCA, clustered with k-means and compared.

## Contents

| Path | What it is |
|---|---|
| `plant_phenotyping.ipynb` | The embedding comparison notebook, with outputs preserved |
| `reports/` | [Scree-plot interpretation](reports/scree_interpretation.md), [cluster report](reports/cluster_report.md), [evaluation report](reports/evaluation_report.md), [integrated report](reports/integrated_report.md) |
| `figures/` | Plots saved by the notebook |
| `results/` | Result tables (CSV) saved by the notebook |
| `requirements.txt` | Pinned package versions |

## Re-running

1. Download the data from the [Kaggle Plant Seedlings Classification competition](https://www.kaggle.com/c/plant-seedlings-classification/data) (sign-in and rule acceptance required). The data is not included in this repository.
2. From the project folder, extract the labelled images:

```bash
mkdir -p data && unzip -q plant-seedlings-classification.zip 'train/*' -d data
```

3. Create the environment (Python 3.12):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

4. Run the notebook:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace plant_phenotyping.ipynb --ExecutePreprocessor.timeout=-1
```

For a quick check on 15 images per species, prefix the command with `SMOKE=15` and replace `--inplace` with `--output-dir artifacts`.

The first run downloads the pretrained weights. Extracted features are cached in `artifacts/`; delete that folder to recompute them.

## Reproducibility notes

- Random seed 42 is used throughout.
- Developed on an Apple M2 with 8 GB RAM (PyTorch `mps` backend). Other hardware can give small numerical differences, and timings will differ.
- A full run took roughly 20 to 25 minutes on that machine.
- The dataset has species labels only. It has no growth-stage labels.

## Headline results

EfficientNet-B0 (87.6% ± 0.5) and ResNet-50 (86.3% ± 1.1) give the most accurate linear probes under five-fold cross-validation (88.1% and 87.2% on the single 80/20 split); ResNet-50 has the highest cluster purity in the main configuration (0.32). Clusters overlap heavily for all features. In the CNN embeddings the first principal component mainly reflects image framing and scale. See `reports/`.
