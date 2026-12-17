"""
Model 1: Infrastructure-based clustering.

Groups network flows by their infrastructure state (hop count, TTL, load,
window size, rate) into clusters -- WITHOUT looking at upf_label at all.
This is unsupervised: the clusters represent naturally-occurring
"infrastructure profiles" in the network (e.g. low-hop/low-load vs
high-hop/high-load paths), not UPF categories directly.

The resulting cluster ID for each flow becomes an input FEATURE for
Model 2, which combines it with application-level features to make the
actual UPF prediction.

Picks k (number of clusters) automatically via silhouette score, unless a
fixed k is passed in.
"""
import argparse
import pickle
import numpy as np
from sklearn.cluster import Birch, KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from preprocessing import InfraFeaturePreprocessor, load_dataframe



class ClusteringModel:
    """Prediction-compatible wrapper for deployment clustering choices."""

    def __init__(self, algorithm="minibatch", n_clusters=6, random_state=42,
                 batch_size=4096, birch_threshold=0.5):
        self.algorithm = algorithm
        self.n_clusters = int(n_clusters)
        self.random_state = random_state
        self.batch_size = batch_size
        self.birch_threshold = birch_threshold

    def fit(self, X):
        if self.algorithm == "kmeans":
            self.estimator_ = KMeans(
                n_clusters=self.n_clusters, random_state=self.random_state, n_init=10,
            )
        elif self.algorithm == "minibatch":
            self.estimator_ = MiniBatchKMeans(
                n_clusters=self.n_clusters, random_state=self.random_state,
                n_init=10, batch_size=self.batch_size,
            )
        elif self.algorithm == "birch":
            self.estimator_ = Birch(
                n_clusters=self.n_clusters, threshold=self.birch_threshold,
            )
        elif self.algorithm == "gmm":
            self.estimator_ = GaussianMixture(
                n_components=self.n_clusters, covariance_type="diag",
                reg_covar=1e-3, random_state=self.random_state, n_init=1,
            )
        else:
            raise ValueError(f"Unsupported clustering algorithm: {self.algorithm}")
        self.estimator_.fit(X)
        labels = self.estimator_.predict(X)
        self.cluster_centers_ = np.vstack([
            X[labels == i].mean(axis=0) if np.any(labels == i) else X.mean(axis=0)
            for i in range(self.n_clusters)
        ]).astype(np.float32)
        return self

    def predict(self, X):
        return self.estimator_.predict(X).astype(np.int64)

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        distances = np.empty((len(X), self.n_clusters), dtype=np.float32)
        for i, center in enumerate(self.cluster_centers_):
            delta = X - center
            distances[:, i] = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        return distances

    def fit_predict(self, X):
        return self.fit(X).predict(X)


def pick_best_k(X, k_range, sample_size=20000, random_state=42):
    """Tries a range of k values, scoring each with silhouette score on a
    random subsample (silhouette is expensive on large datasets)."""
    rng = np.random.RandomState(random_state)
    if len(X) > sample_size:
        idx = rng.choice(len(X), sample_size, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    best_k, best_score = None, -1
    print("Evaluating candidate k values (silhouette score, higher is better):")
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_sample)
        score = silhouette_score(X_sample, labels)
        print(f"  k={k}: silhouette={score:.4f}")
        if score > best_score:
            best_k, best_score = k, score
    print(f"Best k: {best_k} (silhouette={best_score:.4f})")
    return best_k


def train_model1(csv_path, nrows, k, k_search_range, out_path, random_state=42):
    df = load_dataframe(csv_path, nrows=nrows)
    print(f"Loaded {len(df)} rows")

    pre = InfraFeaturePreprocessor()
    X_infra = pre.fit_transform(df)
    print(f"Infrastructure feature matrix: {X_infra.shape}")

    if k is None:
        k = pick_best_k(X_infra, k_search_range, random_state=random_state)

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_infra)

    print(f"\nFinal model: k={k}")
    print("Cluster sizes:")
    unique, counts = np.unique(cluster_labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Cluster {u}: {c} rows ({100*c/len(df):.1f}%)")

    # sanity check: how do UPF classes distribute across clusters? (not used
    # for training -- clustering never saw upf_label -- just a diagnostic to
    # see if infra-based clusters incidentally align with UPF categories)
    if "upf_label" in df.columns:
        import pandas as pd
        check = pd.DataFrame({"cluster": cluster_labels, "upf_label": df["upf_label"].values})
        print("\nUPF label distribution within each cluster (diagnostic only):")
        print(pd.crosstab(check["cluster"], check["upf_label"], normalize="index").round(3))

    with open(out_path, "wb") as f:
        pickle.dump({"kmeans": kmeans, "preprocessor": pre, "k": k}, f)
    print(f"\nSaved Model 1 (clustering) to {out_path}")

    return kmeans, pre, cluster_labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/upf_5gnidd.csv")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--k", type=int, default=None, help="fixed number of clusters; omit to auto-search")
    ap.add_argument("--k_min", type=int, default=3)
    ap.add_argument("--k_max", type=int, default=8)
    ap.add_argument("--out", default="model1_clustering.pkl")
    args = ap.parse_args()

    train_model1(args.csv, args.nrows, args.k, range(args.k_min, args.k_max + 1), args.out)