"""
Shared helpers used by both training (model2_diffusion_gan.py) and
inference (predict_pipeline.py).
"""
import numpy as np
from sklearn.metrics import confusion_matrix
import pandas as pd

from preprocessing import APP_CATEGORICAL_COLS, APP_NUMERIC_COLS


def cluster_count(clusterer):
    """Return the number of output clusters across supported estimators."""
    return int(getattr(clusterer, "n_clusters", getattr(clusterer, "n_components", 0)))


def cond_dim_for(clusterer):
    """Width of Model 1 output: one-hot cluster (k) + distances (k)."""
    return 2 * cluster_count(clusterer)


def build_combined_features(df, infra_pre, clusterer, app_pre, fit_app=False):
    """Model 2 input = [Model 1 output | application features]

    Model 1 output = cluster one-hot (hard assignment)
                   + log1p(distance to every cluster centroid) (soft assignment).
    The soft part tells Model 2 *where inside / between clusters* the flow sits,
    so less infrastructure information is lost than with the cluster ID alone.
    Both parts are still produced purely by Model 1 (infrastructure features only).
    """
    X_infra = infra_pre.transform(df)
    dists = clusterer.transform(X_infra)               # (n, k) distances to cluster centers
    cluster_ids = clusterer.predict(X_infra)
    k = cluster_count(clusterer)
    if dists.shape[1] != k:
        raise ValueError(f"Cluster transform returned {dists.shape[1]} columns; expected {k}")
    cluster_onehot = np.zeros((len(df), k), dtype=np.float32)
    cluster_onehot[np.arange(len(df)), cluster_ids] = 1.0
    soft = np.log1p(dists).astype(np.float32)

    if fit_app:
        X_app, y = app_pre.fit_transform(df)
    else:
        X_app, y = app_pre.transform(df)

    X_combined = np.concatenate([cluster_onehot, soft, X_app], axis=1).astype(np.float32)
    return X_combined, y, cluster_ids



def build_catboost_features(df, infra_pre, clusterer, app_pre, fit_app=False):
    """Build Model 2 features with native string categories for CatBoost."""
    X_combined, y, cluster_ids = build_combined_features(
        df, infra_pre, clusterer, app_pre, fit_app=fit_app)
    cd = cond_dim_for(clusterer)
    num_end = cd + len(APP_NUMERIC_COLS)
    parts = [
        pd.DataFrame(
            X_combined[:, :cd],
            columns=[f"cluster_{i}" for i in range(cd)],
            index=df.index,
        ),
        pd.DataFrame(
            X_combined[:, cd:num_end],
            columns=[f"app_{col}" for col in APP_NUMERIC_COLS],
            index=df.index,
        ),
    ]
    cats = df[APP_CATEGORICAL_COLS].copy()
    for col in APP_CATEGORICAL_COLS:
        cats[col] = cats[col].fillna("__MISSING__").astype(str)
    parts.append(cats)
    return pd.concat(parts, axis=1), y, cluster_ids

def print_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    name_w = max(len(n) for n in class_names)
    header = " " * (name_w + 2) + "  ".join(f"{n[:10]:>10}" for n in class_names)
    print("\nConfusion matrix (rows = true label, cols = predicted label):")
    print(header)
    for i, row in enumerate(cm):
        print(f"{class_names[i]:<{name_w}}  " + "  ".join(f"{v:>10}" for v in row))
    confusions = [(cm[i, j], class_names[i], class_names[j])
                  for i in range(len(class_names)) for j in range(len(class_names))
                  if i != j and cm[i, j] > 0]
    if confusions:
        print("\nTop confusions (true -> predicted, count):")
        for count, t, p in sorted(confusions, reverse=True)[:8]:
            print(f"  {t} -> predicted as {p}: {count} times")