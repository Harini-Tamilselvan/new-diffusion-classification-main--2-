"""Train a two-stage CatBoost UPF classifier and evaluate a held-out split."""
import argparse
import gc
import pickle
import time

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import train_test_split

from features import build_catboost_features
from hierarchical_classifier import HierarchicalUPFClassifier
from model1_clustering import ClusteringModel
from preprocessing import (
    APP_CATEGORICAL_COLS, AppFeaturePreprocessor, InfraFeaturePreprocessor,
    TARGET_COL, load_dataframe,
)


def make_model(iterations, depth, seed, loss):
    return CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=0.05,
        l2_leaf_reg=5, loss_function=loss, random_seed=seed,
        verbose=False, allow_writing_files=False, thread_count=-1,
    )


def score(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        balanced_accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro"),
    )


def train_model(args):
    started = time.time()
    df = load_dataframe(args.csv, nrows=args.nrows)
    if args.sample_frac < 1:
        df = df.groupby(TARGET_COL, group_keys=False).sample(
            frac=args.sample_frac, random_state=args.seed,
        )
    train_val_df, test_df = train_test_split(
        df, test_size=args.test_size, stratify=df[TARGET_COL],
        random_state=args.seed,
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, stratify=train_val_df[TARGET_COL],
        random_state=args.seed,
    )
    print(f"Rows: train={len(train_df):,}; validation={len(val_df):,}; "
          f"test={len(test_df):,}")

    infra_pre = InfraFeaturePreprocessor()
    infra_pre.fit_transform(train_df)
    clusterer = ClusteringModel(
        "minibatch", args.k, args.seed, args.batch_size,
    ).fit(infra_pre.transform(train_df))
    app_pre = AppFeaturePreprocessor()
    X_train, y_train, _ = build_catboost_features(
        train_df, infra_pre, clusterer, app_pre, fit_app=True,
    )
    X_val, y_val, _ = build_catboost_features(
        val_df, infra_pre, clusterer, app_pre,
    )
    classes = app_pre.class_names
    malicious_id = classes.index("NOT_APPLICABLE_MALICIOUS")
    benign_ids = [i for i in range(len(classes)) if i != malicious_id]
    benign_local = {label_id: i for i, label_id in enumerate(benign_ids)}
    y_train_binary = (y_train == malicious_id).astype(np.int64)
    y_val_binary = (y_val == malicious_id).astype(np.int64)
    train_benign_mask, val_benign_mask = y_train != malicious_id, y_val != malicious_id
    y_train_benign = np.asarray([benign_local[int(y)] for y in y_train[train_benign_mask]])
    y_val_benign = np.asarray([benign_local[int(y)] for y in y_val[val_benign_mask]])

    binary = make_model(args.iterations, args.depth, args.seed, "Logloss")
    binary.fit(
        X_train, y_train_binary, cat_features=APP_CATEGORICAL_COLS,
        eval_set=(X_val, y_val_binary), early_stopping_rounds=args.early_stopping,
        use_best_model=True, verbose=False,
    )
    binary_iters = max(1, binary.get_best_iteration() + 1)

    benign = make_model(args.iterations, args.depth, args.seed, "MultiClass")
    benign.fit(
        X_train.loc[train_benign_mask], y_train_benign,
        cat_features=APP_CATEGORICAL_COLS,
        eval_set=(X_val.loc[val_benign_mask], y_val_benign),
        early_stopping_rounds=args.early_stopping,
        use_best_model=True, verbose=False,
    )
    benign_iters = max(1, benign.get_best_iteration() + 1)

    p_val_mal = binary.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.20, 0.801, 0.01)
    candidates = []
    for threshold in thresholds:
        local_pred = benign.predict(X_val).reshape(-1).astype(int)
        global_pred = np.asarray(benign_ids, dtype=int)[local_pred]
        pred = np.full(len(X_val), malicious_id, dtype=int)
        benign_rows = p_val_mal < threshold
        pred[benign_rows] = global_pred[benign_rows]
        candidates.append((score(y_val, pred)[0], threshold, pred))
    val_acc, threshold, val_pred = max(candidates, key=lambda item: item[0])
    print(f"Validation-selected threshold={threshold:.2f}; "
          f"accuracy={val_acc:.4f}; balanced_accuracy={score(y_val, val_pred)[1]:.4f}; "
          f"macro_f1={score(y_val, val_pred)[2]:.4f}")

    # Refit preprocessing and clusters on train + validation, then score test once.
    final_pre = InfraFeaturePreprocessor()
    final_pre.fit_transform(train_val_df)
    final_clusterer = ClusteringModel(
        "minibatch", args.k, args.seed, args.batch_size,
    ).fit(final_pre.transform(train_val_df))
    final_app = AppFeaturePreprocessor()
    X_final, y_final, _ = build_catboost_features(
        train_val_df, final_pre, final_clusterer, final_app, fit_app=True,
    )
    X_test, y_test, _ = build_catboost_features(
        test_df, final_pre, final_clusterer, final_app,
    )
    mal_final = classes.index("NOT_APPLICABLE_MALICIOUS")
    benign_final_ids = [i for i in range(len(classes)) if i != mal_final]
    benign_final_local = {label_id: i for i, label_id in enumerate(benign_final_ids)}
    y_final_binary = (y_final == mal_final).astype(np.int64)
    fit_benign_mask = y_final != mal_final
    y_final_benign = np.asarray([
        benign_final_local[int(y)] for y in y_final[fit_benign_mask]
    ])

    final_binary = make_model(binary_iters, args.depth, args.seed, "Logloss")
    final_binary.fit(
        X_final, y_final_binary, cat_features=APP_CATEGORICAL_COLS, verbose=False,
    )
    final_benign = make_model(benign_iters, args.depth, args.seed, "MultiClass")
    final_benign.fit(
        X_final.loc[fit_benign_mask], y_final_benign,
        cat_features=APP_CATEGORICAL_COLS, verbose=False,
    )
    model = HierarchicalUPFClassifier(
        final_binary, final_benign, threshold, mal_final,
        benign_final_ids, len(classes),
    )
    pred = model.predict(X_test)
    acc, bal_acc, macro_f1 = score(y_test, pred)
    print(f"\nTEST: accuracy={acc:.4f}; balanced_accuracy={bal_acc:.4f}; "
          f"macro_f1={macro_f1:.4f}")
    print(classification_report(
        y_test, pred, labels=list(range(len(classes))),
        target_names=classes, digits=3, zero_division=0,
    ))
    cm = confusion_matrix(y_test, pred, labels=list(range(len(classes))))
    mistakes = [
        (cm[i, j], classes[i], classes[j])
        for i in range(len(classes)) for j in range(len(classes))
        if i != j and cm[i, j]
    ]
    print("Largest confusions:")
    for count, true_name, pred_name in sorted(mistakes, reverse=True)[:8]:
        print(f"  {true_name} -> {pred_name}: {count}")

    if args.refit_full_data:
        print("Refitting final deployment artifacts on the full labeled dataset...")
        del df, train_val_df, test_df, train_df, val_df
        del X_train, X_val, X_final, X_test, y_train, y_val, y_final, y_test
        del binary, benign, final_binary, final_benign, model
        gc.collect()

        full_df = load_dataframe(args.csv, nrows=args.refit_nrows)
        final_pre = InfraFeaturePreprocessor()
        final_pre.fit_transform(full_df)
        final_clusterer = ClusteringModel(
            "minibatch", args.k, args.seed, args.batch_size,
        ).fit(final_pre.transform(full_df))
        final_app = AppFeaturePreprocessor()
        X_full, y_full, _ = build_catboost_features(
            full_df, final_pre, final_clusterer, final_app, fit_app=True,
        )
        mal_final = final_app.class_names.index("NOT_APPLICABLE_MALICIOUS")
        benign_final_ids = [i for i in range(final_app.n_classes) if i != mal_final]
        benign_final_local = {label_id: i for i, label_id in enumerate(benign_final_ids)}
        y_full_binary = (y_full == mal_final).astype(np.int64)
        full_benign_mask = y_full != mal_final
        y_full_benign = np.asarray([
            benign_final_local[int(y)] for y in y_full[full_benign_mask]
        ])

        final_binary = make_model(binary_iters, args.depth, args.seed, "Logloss")
        final_binary.fit(
            X_full, y_full_binary,
            cat_features=APP_CATEGORICAL_COLS, verbose=False,
        )
        final_benign = make_model(benign_iters, args.depth, args.seed, "MultiClass")
        final_benign.fit(
            X_full.loc[full_benign_mask], y_full_benign,
            cat_features=APP_CATEGORICAL_COLS, verbose=False,
        )
        model = HierarchicalUPFClassifier(
            final_binary, final_benign, threshold, mal_final,
            benign_final_ids, final_app.n_classes,
        )
        print(f"Final deployment model trained on {len(full_df):,} labeled rows.")
        del full_df, X_full, y_full, y_full_binary, full_benign_mask, y_full_benign
        gc.collect()

    artifact = {
        "model_type": "hierarchical_catboost",
        "model": model,
        "classes": classes,
        "threshold": threshold,
        "algorithm": "minibatch",
        "k": args.k,
    }
    with open(args.out, "wb") as f:
        pickle.dump(artifact, f)
    with open(args.model1_out, "wb") as f:
        pickle.dump({
            "clusterer": final_clusterer, "kmeans": final_clusterer,
            "preprocessor": final_pre, "k": args.k, "algorithm": "minibatch",
        }, f)
    with open(args.app_pre_out, "wb") as f:
        pickle.dump(final_app, f)
    print(f"Saved classifier: {args.out}")
    print(f"Saved clusterer: {args.model1_out}")
    print(f"Saved app preprocessor: {args.app_pre_out}")
    print(f"Elapsed: {time.time() - started:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="data/upf_5gnidd.csv")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--sample_frac", type=float, default=1.0)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--early_stopping", type=int, default=80)
    ap.add_argument("--refit_full_data", action="store_true", help="after holdout scoring, refit deployment artifacts on all rows")
    ap.add_argument("--refit_nrows", type=int, default=None, help="optional row cap for the final deployment refit")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="new_experiment/model2_hierarchical_catboost.pkl")
    ap.add_argument("--model1_out", default="new_experiment/model1_hierarchical.pkl")
    ap.add_argument("--app_pre_out", default="new_experiment/app_preprocessor_hierarchical.pkl")
    train_model(ap.parse_args())
