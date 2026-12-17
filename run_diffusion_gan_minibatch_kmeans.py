"""
Two-Model UPF classifier:  Model 1 = MiniBatch KMeans (infrastructure features)
                           Model 2 = Diffusion-GAN classifier (repo's diffusion_gan.py)

Put this file in the repo root (next to diffusion_gan.py) and run:
    python run_diffusion_gan_minibatch_kmeans.py                    # full dataset
    python run_diffusion_gan_minibatch_kmeans.py --nrows 100000     # random 100k-row sample (faster)

Prints accuracy, balanced accuracy, precision/recall/F1 (macro + weighted), MCC,
ROC-AUC, per-class report, confusion matrix and timing. Saves models + metrics.

Add --route to also run load-based routing (linear load model + 3GPP slice rules) on the
test-set predictions -- needs load_routing.py in the same folder:
    python run_diffusion_gan_minibatch_kmeans.py --nrows 100000 --route
"""
import argparse, json, pickle, time

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

import load_routing
from diffusion_gan import DiffusionGANClassifier
from features import build_combined_features, cond_dim_for, print_confusion_matrix
from preprocessing import (AppFeaturePreprocessor, InfraFeaturePreprocessor,
                           TARGET_COL, load_dataframe)


def main(a):
    # ------------------------------------------------------------------ data
    df = load_dataframe(a.csv)
    if a.nrows:
        df = df.sample(n=min(a.nrows, len(df)), random_state=a.seed).reset_index(drop=True)
    print(f"Loaded {len(df)} rows")
    train_full, test_df = train_test_split(df, test_size=0.2, stratify=df[TARGET_COL], random_state=a.seed)
    train_df, val_df = train_test_split(train_full, test_size=0.1, stratify=train_full[TARGET_COL], random_state=a.seed)
    print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)}")

    # ------------------------------------------- Model 1: MiniBatch KMeans
    infra_pre = InfraFeaturePreprocessor()
    X_infra = infra_pre.fit_transform(train_df)
    t0 = time.time()
    kmeans = MiniBatchKMeans(n_clusters=a.k, batch_size=4096, n_init=10, random_state=a.seed).fit(X_infra)
    print(f"\n[Model 1] MiniBatchKMeans k={a.k} fitted in {time.time() - t0:.1f}s | "
          f"cluster sizes: {np.bincount(kmeans.predict(X_infra), minlength=a.k).tolist()}")

    # --------------------------------------- Model 2: Diffusion-GAN training
    app_pre = AppFeaturePreprocessor()
    X_tr, y_tr, _ = build_combined_features(train_df, infra_pre, kmeans, app_pre, fit_app=True)
    X_va, y_va, _ = build_combined_features(val_df, infra_pre, kmeans, app_pre)
    X_te, y_te, _ = build_combined_features(test_df, infra_pre, kmeans, app_pre)

    cond_dim = cond_dim_for(kmeans)
    feat_dim = X_tr.shape[1] - cond_dim
    print(f"[Model 2] conditioning dim={cond_dim}, application features={feat_dim}, "
          f"classes={app_pre.class_names}")
    clf = DiffusionGANClassifier(
        cond_dim=cond_dim, n_classes=app_pre.n_classes, feat_dim=feat_dim,
        gan_epochs=a.gan_epochs, ft_epochs=a.ft_epochs, batch_size=a.batch_size,
        patience=a.patience, seed=a.seed)
    print(f"Training Diffusion-GAN on {clf.device}\n")
    t0 = time.time()
    clf.fit(X_tr, y_tr, X_va, y_va)
    train_sec = time.time() - t0

    # ------------------------------------------------------------ evaluation
    t0 = time.time()
    proba = clf.predict_proba(X_te)
    infer_ms = (time.time() - t0) / len(X_te) * 1000 * 1000
    preds = proba.argmax(axis=1)

    m = {
        "accuracy": accuracy_score(y_te, preds),
        "balanced_accuracy": balanced_accuracy_score(y_te, preds),
        "precision_macro": precision_score(y_te, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(y_te, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(y_te, preds, average="macro"),
        "precision_weighted": precision_score(y_te, preds, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_te, preds, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_te, preds, average="weighted"),
        "mcc": matthews_corrcoef(y_te, preds),
        "roc_auc_ovr_macro": roc_auc_score(y_te, proba, multi_class="ovr", average="macro"),
    }
    m = {k: round(float(v), 4) for k, v in m.items()}
    m.update(train_seconds=round(train_sec, 1), infer_ms_per_1k_flows=round(infer_ms, 2),
             test_rows=int(len(y_te)), k=a.k)

    print("\n" + "=" * 70)
    print("  Diffusion-GAN + MiniBatch KMeans -- test-set performance")
    print("=" * 70)
    for key, val in m.items():
        print(f"  {key:<24s} {val}")
    print("\nPer-class report:")
    print(classification_report(y_te, preds, target_names=app_pre.class_names, digits=3))
    print_confusion_matrix([app_pre.class_names[i] for i in y_te],
                           [app_pre.class_names[i] for i in preds], app_pre.class_names)

    # ----------------------------------------------------------------- save
    with open(f"{a.out_prefix}_model1.pkl", "wb") as f:
        pickle.dump({"kmeans": kmeans, "preprocessor": infra_pre, "k": a.k}, f)
    clf.save(f"{a.out_prefix}_model2.pt")
    with open(f"{a.out_prefix}_app_preprocessor.pkl", "wb") as f:
        pickle.dump(app_pre, f)
    with open(f"{a.out_prefix}_metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    print(f"\nSaved: {a.out_prefix}_model1.pkl, _model2.pt, _app_preprocessor.pkl, _metrics.json")

    # ------------------------------------------------- load-based routing (optional)
    if a.route:
        load_routing.route_and_report(
            test_df, [app_pre.class_names[i] for i in y_te], [app_pre.class_names[i] for i in preds],
            a, out_json=f"{a.out_prefix}_routing.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/upf_5gnidd.csv")
    ap.add_argument("--nrows", type=int, default=None, help="random sample size (default: all rows)")
    ap.add_argument("--k", type=int, default=8, help="number of MiniBatch KMeans clusters")
    ap.add_argument("--gan_epochs", type=int, default=12)
    ap.add_argument("--ft_epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_prefix", default="minibatch_gan")
    ap.add_argument("--route", action="store_true", help="also run load-based routing on the test predictions")
    load_routing.add_routing_args(ap)
    main(ap.parse_args())