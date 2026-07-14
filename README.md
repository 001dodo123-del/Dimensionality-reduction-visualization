# PCA Visualization

A simple, beginner-friendly script that demonstrates Principal
Component Analysis (PCA) for dimensionality reduction, using the
classic Iris flower dataset.

## What it does

The Iris dataset has 4 numeric features per flower (sepal length,
sepal width, petal length, petal width) across 3 species. That's too
many dimensions to plot directly, so this script uses PCA to reduce
those 4 features down to 2, which we can then visualize on a normal
scatter plot.

Steps in `main.py`:

1. **Load data** — 150 flower samples, 4 features each.
2. **Scale data** — standardize features so PCA isn't biased toward
   features with larger numeric ranges.
3. **Apply PCA** — reduce from 4 dimensions to 2 principal components.
4. **Plot** — scatter plot of the 2 components, colored by species,
   with the percentage of variance each component explains.

## Requirements

- Python 3.9+
- scikit-learn
- matplotlib

## Setup

1. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the script:

```bash
python main.py
```

This prints the shape of the data before and after PCA, along with the
explained variance ratio, and opens a scatter plot window showing the
flowers grouped by species in 2D.

## Project Structure

```
pca_visualization/
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Learn more

- [PCA explained visually (setosa.io)](https://setosa.io/ev/principal-component-analysis/)
- [scikit-learn PCA docs](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
