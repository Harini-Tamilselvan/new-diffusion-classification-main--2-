"""
Classify new/unseen flows using the full Two-Model pipeline:
    Model 1 (infrastructure clustering)  -> infrastructure cluster
    Model 2 (Diffusion-GAN)      -> cluster + application features -> upf_label
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

from hierarchical_classifier import HierarchicalUPFClassifier
from features import build_catboost_features, build_combined_features


def load_models(model1_path, model2_path, app_pre_path):
    with open(model1_path, "rb") as f:
        m1 = pickle.load(f)
    if model2_path.endswith((".pkl", ".pickle")):
        with open(model2_path, "rb") as f:
            artifact = pickle.load(f)
        if artifact.get("model_type") == "hierarchical_catboost":
            clf = artifact["model"]
        else:
            raise ValueError(f"Unsupported classifier artifact: {model2_path}")
    else:
        from diffusion_gan import DiffusionGANClassifier
        clf = DiffusionGANClassifier.load(model2_path)
    with open(app_pre_path, "rb") as f:
        app_pre = pickle.load(f)
    clusterer = m1["clusterer"] if "clusterer" in m1 else m1["kmeans"]
    return clusterer, m1["preprocessor"], clf, app_pre


def predict(flow_df, clusterer, infra_pre, clf, app_pre):
    df = flow_df.copy()
    if "upf_label" not in df.columns:
        df["upf_label"] = app_pre.class_names[0]  # placeholder, unused for prediction

    if isinstance(clf, HierarchicalUPFClassifier):
        X_model, _, cluster_ids = build_catboost_features(
            df, infra_pre, clusterer, app_pre, fit_app=False
        )
        preds = clf.predict(X_model)
        confidence = clf.confidence(X_model, preds)
    else:
        X_model, _, cluster_ids = build_combined_features(
            df, infra_pre, clusterer, app_pre, fit_app=False
        )
        proba = clf.predict_proba(X_model)
        preds = proba.argmax(axis=1)
        confidence = proba.max(axis=1)
    pred_labels = [app_pre.class_names[i] for i in preds]
    return pred_labels, cluster_ids, confidence


def main(csv_path, model1_path, model2_path, app_pre_path, out_path):
    clusterer, infra_pre, clf, app_pre = load_models(model1_path, model2_path, app_pre_path)
    flows = pd.read_csv(csv_path, low_memory=False)

    pred_labels, cluster_ids, confidence = predict(flows, clusterer, infra_pre, clf, app_pre)

    flows["infra_cluster"] = cluster_ids
    flows["upf_decision"] = pred_labels
    flows["upf_confidence"] = confidence.round(4)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    flows.to_csv(out_path, index=False)

    print(f"Classified {len(flows)} flows -> saved to {out_path}")
    print(pd.Series(pred_labels).value_counts())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model1", default="model1_clustering.pkl")
    ap.add_argument("--model2", default="model2_diffusion_gan.pt")
    ap.add_argument("--app_pre", default="model2_app_preprocessor.pkl")
    ap.add_argument("--out", default="upf_predictions_v3.csv")
    args = ap.parse_args()
    main(args.csv, args.model1, args.model2, args.app_pre, args.out)