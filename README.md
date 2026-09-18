# Obesity Behaviour Clustering with Unsupervised Learning

## Value proposition

This project turns behavioural and lifestyle data into interpretable population segments without using the obesity label to form the clusters. It demonstrates an end-to-end unsupervised-learning workflow: exploratory analysis, mixed-type preprocessing, dimensionality reduction, three clustering strategies, quantitative comparison, post-hoc validation against the known category, and reusable preprocessing artifacts for downstream work.

## Overview

The repository is a notebook-based machine-learning group project built around `ObesityDataSet.csv`. The dataset contains 2,111 records and 17 columns describing demographics, eating habits, activity, and related behaviours, with `NObeyesdad` as the observed obesity-category field.

The notebook deliberately keeps `NObeyesdad` out of cluster formation. It is used only after clustering for interpretation and post-hoc validation. This distinction makes the work an unsupervised segmentation exercise rather than a supervised obesity classifier.

## Features

- Exploratory analysis of feature distributions, numeric relationships, and the target-category distribution.
- Preprocessing of numeric and categorical behaviour variables, including scaling and one-hot encoding.
- PCA-based dimensionality reduction for visualization and analysis.
- Comparison of **KMeans**, **agglomerative hierarchical clustering**, and **DBSCAN**.
- K-distance analysis to inform the DBSCAN `eps` choice, plus a dendrogram and cluster visualizations.
- Evaluation with silhouette, Davies–Bouldin, and Calinski–Harabasz scores.
- Post-hoc comparison of KMeans assignments with `NObeyesdad` using a crosstab, Adjusted Rand Index (ARI), and Normalized Mutual Information (NMI).
- Export of fitted preprocessing objects and a CSV containing the original rows with cluster assignments.

## Tech stack

- **Python** in **Jupyter Notebook** (`Main.ipynb`)
- **pandas** and **NumPy** for tabular data handling
- **scikit-learn** for preprocessing, PCA, clustering, and evaluation metrics
- **SciPy** for hierarchical clustering visualizations
- **Matplotlib** and **seaborn** for plots
- **pickle** for serializing fitted preprocessing objects

No package manifest or automated entry point is included in the repository; the dependency list above is inferred from the notebook imports.

## Repository structure

```text
.
├── Main.ipynb                         # Complete analysis and modeling workflow
├── ObesityDataSet.csv                 # Input dataset (2,111 rows, 17 columns)
├── obesity_with_clusters.csv          # Saved dataset with three cluster-label columns
├── scaler.pkl                         # Fitted scaler serialized by the notebook
├── onehot_encoder.pkl                 # Fitted one-hot encoder serialized by the notebook
├── *.png                              # EDA, clustering, and diagnostic plots
└── README.md
```

The exact plot filenames currently committed include `Distribution plot.png`, `Target Distribution plot.png`, `box plot of numeric.png`, `correlation heatmap of numeric.png`, `Dendrogram.png`, `KMeans plots.png`, `k-distance plot.png`, and `k-means cluster assignment.png`.

## Workflow

```mermaid
flowchart LR
    A[ObesityDataSet.csv] --> B[Data understanding and EDA]
    B --> C[Preprocess numeric and categorical features]
    C --> D[PCA and cluster diagnostics]
    D --> E[KMeans / hierarchical / DBSCAN]
    E --> F[Internal metrics]
    E --> G[Post-hoc comparison with NObeyesdad]
    E --> H[Save labels and preprocessing artifacts]
```

### Analysis and modeling workflow

The notebook is organized into eight phases:

1. **Data understanding and setup**: load the CSV and define the analysis tools.
2. **Exploratory data analysis**: inspect distributions, relationships, and category balance.
3. **Preprocessing**: transform the mixed numeric/categorical feature set and prepare the matrix used for clustering.
4. **Dimensionality reduction**: apply PCA and use projections for visualization.
5. **Clustering**: fit KMeans, agglomerative clustering, and DBSCAN; use a dendrogram and k-distance plot as diagnostics.
6. **Evaluation**: calculate internal clustering metrics.
7. **Post-hoc validation**: compare clusters with `NObeyesdad` only after the unsupervised models have been fit.
8. **Artifact export**: write the labeled CSV and serialize the scaler and one-hot encoder.

## Setup and usage

The repository does not contain `requirements.txt`, `environment.yml`, or another package manifest. Create a Python environment and install the libraries imported by `Main.ipynb`:

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn scipy
```

Launch Jupyter from the repository root:

```bash
jupyter notebook Main.ipynb
```

Run the notebook from top to bottom. It reads `ObesityDataSet.csv` from the working directory, displays the exploratory and clustering plots, evaluates the three models, and writes or refreshes:

- `scaler.pkl`
- `onehot_encoder.pkl`
- `obesity_with_clusters.csv`

The committed serialized objects are scikit-learn artifacts and therefore should be loaded only in an environment with compatible Python and scikit-learn versions. The notebook is the source of truth for the preprocessing and modeling sequence.

## Results and current status

The notebook contains completed runs and committed visual outputs. The reported internal metrics are:

| Model | Silhouette (higher is better) | Davies–Bouldin (lower is better) | Calinski–Harabasz (higher is better) |
|---|---:|---:|---:|
| KMeans | 0.284 | 1.431 | 615.3 |
| Hierarchical | 0.253 | 1.754 | 547.9 |
| DBSCAN | 0.370 | 1.019 | 283.7 |

For the committed DBSCAN configuration (`eps=0.5`, `min_samples=5`), the notebook reports 15 clusters and 292 noise points. On the post-hoc KMeans comparison with `NObeyesdad`, it reports **ARI = 0.162** and **NMI = 0.226**.

These results support DBSCAN as the strongest option on the reported silhouette and Davies–Bouldin measures, while the relatively low ARI/NMI indicate that the discovered behaviour segments do not closely reproduce the observed obesity categories. The project is therefore best described as a completed exploratory clustering study, not a production classifier or a deployed application. The generated labeled CSV currently contains 2,087 rows, fewer than the 2,111-row source CSV; rerunning the notebook is recommended when exact preprocessing provenance is required.

## Future improvements

- Add a pinned dependency manifest and record the Python/scikit-learn versions used to produce the serialized artifacts.
- Make data cleaning and row filtering explicit so the 2,111-to-2,087 row difference is reproducible and auditable.
- Tune clustering hyperparameters systematically and assess stability across random seeds and resamples.
- Improve cluster interpretation with named profiles, feature summaries, and uncertainty/noise analysis rather than relying only on numeric labels.
- Add a small reproducible execution script or notebook validation workflow for automated checks.
- If the goal becomes prediction rather than segmentation, build and evaluate a separate supervised model with a clearly defined train/test protocol.

## Scope and artifacts

This repository contains the analysis notebook, its source CSV, generated diagnostic images, serialized preprocessing objects, and a cluster-labeled CSV intended for team reuse. It does not include a web service, deployment configuration, or an automated pipeline.

## License

No license file is included in the repository.

## Acknowledgement

The data source is not identified in the repository files; this README therefore does not attribute the CSV to an external dataset provider.

## Disclaimer

The clusters are exploratory analytical groupings and should not be interpreted as medical diagnoses or clinical recommendations.

## Author

[Anas S. Muhammed](https://github.com/Anas-S-Muhammed)

Repository: [Anas-S-Muhammed/ML_Group_Project](https://github.com/Anas-S-Muhammed/ML_Group_Project)
