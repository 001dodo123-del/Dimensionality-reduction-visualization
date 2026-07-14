"""
PCA Visualization:-
We use the classic Iris flower dataset (4 features, 3 flower species)
and reduce it down to 2 principal components.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def load_data():
    """Load the Iris dataset (4 numeric features, 150 samples)."""
    iris = load_iris()
    return iris.data, iris.target, iris.target_names


def scale_data(features):
    """
    Standardize features (mean = 0, std = 1).
    PCA is sensitive to scale, so this step matters.
    """
    scaler = StandardScaler()
    return scaler.fit_transform(features)


def apply_pca(scaled_features, n_components=2):
    """Reduce the data down to n_components dimensions using PCA."""
    pca = PCA(n_components=n_components)
    reduced_features = pca.fit_transform(scaled_features)
    return reduced_features, pca


def plot_pca(reduced_features, labels, label_names, explained_variance):
    """Scatter plot of the 2 principal components, colored by species."""
    plt.figure(figsize=(8, 6))

    for i, name in enumerate(label_names):
        plt.scatter(
            reduced_features[labels == i, 0],
            reduced_features[labels == i, 1],
            label=name,
            alpha=0.8,
        )

    total_variance = sum(explained_variance) * 100
    plt.title(f"PCA of Iris Dataset ({total_variance:.1f}% variance explained)")
    plt.xlabel(f"Principal Component 1 ({explained_variance[0] * 100:.1f}%)")
    plt.ylabel(f"Principal Component 2 ({explained_variance[1] * 100:.1f}%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    # Step 1: Load the original 4-dimensional data
    features, labels, label_names = load_data()
    print(f"Original data shape: {features.shape}  (samples, features)")

    # Step 2: Scale the data before applying PCA
    scaled_features = scale_data(features)

    # Step 3: Reduce from 4 dimensions down to 2
    reduced_features, pca = apply_pca(scaled_features, n_components=2)
    print(f"Reduced data shape: {reduced_features.shape}  (samples, components)")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")

    # Step 4: Visualize the result
    plot_pca(reduced_features, labels, label_names, pca.explained_variance_ratio_)


if __name__ == "__main__":
    main()
