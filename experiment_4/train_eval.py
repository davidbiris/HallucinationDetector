import os
import glob
import numpy as np
import pandas as pd
import argparse

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    accuracy_score,
)

import matplotlib.pyplot as plt

FILE_PATTERN = "hallucination_detector_dataset*.csv"
RANDOM_STATE = 42
FILTER_PARSE_OK = True

FEATURES_ALL = [
    "self_conf",
    "internal_conf",
    "consistency",
    "vote_margin",
    "vote_entropy",
    "vote_top_count",
    "vote_second_count",
    "vote_num_unique",
    "internal_present",
]

BASELINE_FEATURES = [
    "self_conf",
    "internal_conf",
    "consistency",
]

COVERAGES = [1.00, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
SAVE_PLOTS = True
PLOTS_DIR = "detector_plots"

ML_MODELS = {
    "lr": LogisticRegression(max_iter=4000, class_weight=None),
    "svc": SVC(probability=True, random_state=RANDOM_STATE),
    "rf": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "gbc": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "mlp": MLPClassifier(max_iter=1000, random_state=RANDOM_STATE)
}

def risk_coverage_curve(y_true: np.ndarray, p_correct: np.ndarray):
    order = np.argsort(-p_correct)
    y_sorted = y_true[order]
    n = len(y_sorted)

    coverages = np.arange(1, n + 1) / n
    accs = np.cumsum(y_sorted) / np.arange(1, n + 1)
    risks = 1.0 - accs
    return coverages, risks, accs

def risk_at_coverages(y_true: np.ndarray, p_correct: np.ndarray, coverages=COVERAGES):
    order = np.argsort(-p_correct)
    y_sorted = y_true[order]
    n = len(y_sorted)

    rows = []
    for c in coverages:
        k = max(1, int(round(c * n)))
        kept = y_sorted[:k]
        acc = kept.mean()
        risk = 1.0 - acc
        rows.append({"coverage": c, "kept": k, "acc": float(acc), "risk": float(risk)})
    return pd.DataFrame(rows)

def fit_model(X_train, y_train, model_key="lr"):
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", ML_MODELS[model_key]),
        ]
    )
    clf.fit(X_train, y_train)
    return clf

def eval_predictions(name: str, y_true: np.ndarray, p_correct: np.ndarray):
    auroc = roc_auc_score(y_true, p_correct)
    auprc = average_precision_score(y_true, p_correct)
    brier = brier_score_loss(y_true, p_correct)

    y_hat = (p_correct >= 0.5).astype(int)
    acc_05 = accuracy_score(y_true, y_hat)

    table = risk_at_coverages(y_true, p_correct)

    return {
        "name": name,
        "AUROC": float(auroc),
        "AUPRC": float(auprc),
        "Brier": float(brier),
        "Acc@0.5": float(acc_05),
        "risk_coverage_table": table,
    }

def print_eval(result):
    print("\n" + "-" * 60)
    print(result["name"])
    print("-" * 60)
    print(f"AUROC   : {result['AUROC']:.3f}")
    print(f"AUPRC   : {result['AUPRC']:.3f}")
    print(f"Brier   : {result['Brier']:.3f}")
    print(f"Acc@0.5 : {result['Acc@0.5']:.3f}")
    print("\nRisk/Coverage:")
    print(result["risk_coverage_table"].to_string(index=False))

def plot_risk_coverage(results, y_true, save_path=None, title="Risk-Coverage Curve"):
    plt.figure()
    for name, p in results:
        cov, risk, _ = risk_coverage_curve(y_true, p)
        plt.plot(cov, risk, label=name)
    plt.xlabel("Coverage (fraction answered)")
    plt.ylabel("Risk (error rate on answered)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    else:
        plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Evaluate Hallucination Detector with various ML models")
    parser.add_argument("--ml_model", type=str, default="lr", choices=list(ML_MODELS.keys()) + ["all"])
    args = parser.parse_args()

    target_files = glob.glob(FILE_PATTERN)

    if not target_files:
        print(f"Could not find any files")
        return

    if SAVE_PLOTS:
        os.makedirs(PLOTS_DIR, exist_ok=True)

    master_summary_rows = []
    models_to_run = list(ML_MODELS.keys()) if args.ml_model == "all" else [args.ml_model]

    for file_path in target_files:
        base_name = os.path.basename(file_path).replace("hallucination_detector_dataset_", "").replace(".csv", "")
        if not base_name:
            base_name = "default_dataset"

        print("\n" + "=" * 80)
        print(f"TRAINING & EVALUATING ON: {base_name.upper()}")
        print("=" * 80)

        df = pd.read_csv(file_path)

        if FILTER_PARSE_OK and "parse_ok" in df.columns:
            df = df[df["parse_ok"] == 1].copy()

        needed_cols = FEATURES_ALL + ["is_correct"]
        df = df.dropna(subset=needed_cols).copy()

        if len(df) < 10:
            continue

        df["is_correct"] = df["is_correct"].astype(int)

        try:
            train_df, test_df = train_test_split(
                df,
                test_size=0.25,
                random_state=RANDOM_STATE,
                stratify=df["is_correct"],
            )
        except ValueError as e:
            print(f"Error during split")
            continue

        X_train = train_df[FEATURES_ALL].values
        y_train = train_df["is_correct"].values
        X_test = test_df[FEATURES_ALL].values
        y_test = test_df["is_correct"].values

        print(f"Loaded {len(df)} rows (train={len(train_df)}, test={len(test_df)}).")
        base_acc = max(y_test.mean(), 1-y_test.mean())
        print(f"Base accuracy (always guess majority) on test: {base_acc:.3f}")

        for m_key in models_to_run:
            print(f"\n--- Testing Classifier: {m_key.upper()} ---")

            model_all = fit_model(X_train, y_train, model_key=m_key)
            p_all = model_all.predict_proba(X_test)[:, 1]
            res_all = eval_predictions(f"Multi-signal ({m_key.upper()})", y_test, p_all)
            print_eval(res_all)

            baseline_curves = []
            baseline_results = []
            feat_idx = {f: i for i, f in enumerate(FEATURES_ALL)}

            for feat in BASELINE_FEATURES:
                p = X_test[:, feat_idx[feat]].astype(float)
                p_clip = np.clip(p, 0.0, 1.0)
                res = eval_predictions(f"Baseline: {feat}", y_test, p_clip)
                baseline_results.append(res)
                baseline_curves.append((f"Baseline: {feat}", p_clip))

            ablation_results = []
            for drop_feat in ["self_conf", "internal_conf", "consistency"]:
                feats = [f for f in FEATURES_ALL if f != drop_feat]
                X_train_a = train_df[feats].values
                X_test_a = test_df[feats].values

                m = fit_model(X_train_a, y_train, model_key=m_key)
                p = m.predict_proba(X_test_a)[:, 1]
                res = eval_predictions(f"Ablation (drop {drop_feat})", y_test, p)
                ablation_results.append((res, p))

            if SAVE_PLOTS:
                plot_path = os.path.join(PLOTS_DIR, f"{base_name}_{m_key}_risk_coverage.png")
                curves = [(f"Multi-signal {m_key.upper()}", p_all)] + baseline_curves + [(r["name"], p) for r, p in ablation_results]
                plot_risk_coverage(curves, y_test, save_path=plot_path, title=f"Risk-Coverage Curve ({base_name} - {m_key.upper()})")

            def pack_row(res_obj):
                return {
                    "dataset": base_name,
                    "classifier": m_key.upper(),
                    "model_setup": res_obj["name"],
                    "AUROC": res_obj["AUROC"],
                    "AUPRC": res_obj["AUPRC"],
                    "Brier": res_obj["Brier"],
                    "Acc@0.5": res_obj["Acc@0.5"],
                }

            master_summary_rows.append(pack_row(res_all))
            for res in baseline_results:
                master_summary_rows.append(pack_row(res))
            for (res, _) in ablation_results:
                master_summary_rows.append(pack_row(res))

    if master_summary_rows:
        master_summary = pd.DataFrame(master_summary_rows)
        master_summary = master_summary.sort_values(by=["dataset", "classifier", "AUROC"], ascending=[True, True, False])

        summary_path = os.path.join(PLOTS_DIR if SAVE_PLOTS else ".", "master_summary_metrics.csv")
        master_summary.to_csv(summary_path, index=False)

        print(f"Saved summary CSV: {summary_path}")
    else:
        print("\nNo datasets processed")

if __name__ == "__main__":
    main()
