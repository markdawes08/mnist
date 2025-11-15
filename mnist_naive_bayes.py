#!/usr/bin/env python3

import numpy as np
import pandas as pd


def load_data(filename):
    """
    Load MNIST CSV with 'labels' and pixel columns '0'..'783'.
    Returns X in [0,1] and integer labels y.
    """
    df = pd.read_csv(filename)

    # Drop extra index columns if they exist
    for col in ("index", "Unnamed: 0"):
        if col in df.columns:
            df = df.drop(columns=[col])

    pixel_cols = [str(i) for i in range(784)]
    X = df[pixel_cols].values.astype(np.float64)
    X = X / 255.0  # scale to [0, 1]

    y = df["labels"].values.astype(np.int64)
    return X, y


def fit_pca(X, n_components=50):
    """
    Very simple PCA:
    1) center the data
    2) compute covariance matrix
    3) eigen-decompose and keep the top components
    """
    # center
    mean = X.mean(axis=0)
    X_centered = X - mean

    # covariance matrix of shape (784, 784)
    cov = np.cov(X_centered, rowvar=False)

    # eigenvalues and eigenvectors
    eigvals, eigvecs = np.linalg.eigh(cov)

    # sort eigenvectors by descending eigenvalue
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx[:n_components]]

    # return mean and the top principal directions
    return mean, eigvecs


def transform_pca(X, mean, components):
    """
    Project X onto PCA components.
    X: (n_samples, 784)
    components: (784, n_components)
    """
    X_centered = X - mean
    return X_centered @ components


def train_gaussian_nb(X_train, y_train):
    """
    Gaussian Naive Bayes in PCA space.

    For each class c and each feature j:
      compute mean[c, j], var[c, j] and class prior P(c).
    """
    classes = np.unique(y_train)
    n_classes = len(classes)
    n_features = X_train.shape[1]

    means = np.zeros((n_classes, n_features), dtype=np.float64)
    vars_ = np.zeros((n_classes, n_features), dtype=np.float64)
    log_priors = np.zeros(n_classes, dtype=np.float64)

    for idx, c in enumerate(classes):
        X_c = X_train[y_train == c]
        log_priors[idx] = np.log(X_c.shape[0] / X_train.shape[0])
        means[idx, :] = X_c.mean(axis=0)
        # add small value so we don't divide by zero
        vars_[idx, :] = X_c.var(axis=0) + 1e-6

    return classes, log_priors, means, vars_


def predict_gaussian_nb(X, classes, log_priors, means, vars_):
    """
    Predict labels for X using Gaussian Naive Bayes.

    log P(x | c) = sum_j [ -0.5 * log(2*pi*var[c,j])
                           -0.5 * (x_j - mean[c,j])^2 / var[c,j] ]
    log P(c | x) ∝ log P(x | c) + log P(c)
    """
    n_samples = X.shape[0]
    n_classes = classes.shape[0]
    log_probs = np.zeros((n_samples, n_classes), dtype=np.float64)

    # Precompute constant part: -0.5 * log(2*pi*var)
    const = -0.5 * (np.log(2.0 * np.pi) + np.log(vars_))

    for idx in range(n_classes):
        mean = means[idx]
        var = vars_[idx]
        diff = X - mean
        # per-feature log-likelihood
        log_likelihood = const[idx] - 0.5 * (diff ** 2) / var
        # sum over features and add log prior
        log_px_c = log_likelihood.sum(axis=1)
        log_probs[:, idx] = log_px_c + log_priors[idx]

    best = np.argmax(log_probs, axis=1)
    return classes[best]


def main():
    train_file = "MNIST_train.csv"
    test_file = "MNIST_test.csv"

    print("Loading training data...")
    X_train, y_train = load_data(train_file)
    print("Training samples:", X_train.shape[0])

    print("Loading test data...")
    X_test, y_test = load_data(test_file)
    print("Test samples:", X_test.shape[0])

    # ----- PCA step -----
    print("Fitting PCA (50 components)...")
    mean, components = fit_pca(X_train, n_components=50)

    print("Projecting data to PCA space...")
    X_train_pca = transform_pca(X_train, mean, components)
    X_test_pca = transform_pca(X_test, mean, components)

    # ----- Gaussian Naive Bayes in PCA space -----
    print("Training Gaussian Naive Bayes...")
    classes, log_priors, means, vars_ = train_gaussian_nb(X_train_pca, y_train)

    print("Predicting on test set...")
    y_pred = predict_gaussian_nb(X_test_pca, classes, log_priors, means, vars_)

    accuracy = (y_pred == y_test).mean()
    print("Test accuracy:", accuracy)


if __name__ == "__main__":
    main()
