import os
import glob
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

FILE_PATTERN = "prompt_styles_dataset_*.csv"
RANDOM_STATE = 42
FILTER_PARSE_OK = True

FEATURES = [
    "self_conf",
    "internal_conf",
    "internal_present",
    "consistency",
    "vote_margin",
    "vote_entropy",
    "vote_top_count",
    "vote_second_count",
    "vote_num_unique",
]

COVERAGES = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50]

def fit_detector(train_df):
    X = train_df[FEATURES].values
    y = train_df["is_correct"].values.astype(int)

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=4000)),
    ])
    clf.fit(X, y)
    return clf

def risk_at_coverages(y_true, p_correct, coverages=COVERAGES):
    order = np.argsort(-p_correct)
    y_sorted = y_true[order]
    n = len(y_sorted)

    rows = []
    for c in coverages:
        k = max(1, int(round(c * n)))
        kept = y_sorted[:k]
        acc = kept.mean()
        risk = 1.0 - acc
        rows.append((c, k, float(acc), float(risk)))
    return rows

def eval_model(name, y_true, p_correct):
    y_true = y_true.astype(int)
    p = np.clip(p_correct.astype(float), 0.0, 1.0)

    auroc = roc_auc_score(y_true, p) if len(np.unique(y_true)) > 1 else float("nan")
    auprc = average_precision_score(y_true, p) if len(np.unique(y_true)) > 1 else float("nan")
    brier = brier_score_loss(y_true, p)

    return {
        "name": name,
        "AUROC": auroc,
        "AUPRC": auprc,
        "Brier": brier,
        "risk_coverage": risk_at_coverages(y_true, p),
    }

def print_eval(res):
    print("\n" + "-"*90)
    print(res["name"])
    print("-"*90)
    print(f"AUROC: {res['AUROC']:.3f}   AUPRC: {res['AUPRC']:.3f}   Brier: {res['Brier']:.3f}")
    print("Risk-Coverage")
    print(" coverage  kept    acc     risk")
    for c, k, acc, risk in res["risk_coverage"]:
        print(f"  {c:>6.2f}  {k:>4d}  {acc:>6.3f}  {risk:>6.3f}")

def main():
    target_files = glob.glob(FILE_PATTERN)

    if not target_files:
        print(f"Could not find any files.")
        return

    master_summary_rows = []

    for file_path in target_files:
        base_name = os.path.basename(file_path).replace("prompt_styles_dataset_", "").replace(".csv", "")
        if not base_name:
            base_name = "default_dataset"

        print("\n" + "="*90)
        print(f"EVALUATING DATASET: {base_name.upper()}")
        print("="*90)

        df = pd.read_csv(file_path)

        if FILTER_PARSE_OK and "parse_ok" in df.columns:
            df = df[df["parse_ok"] == 1].copy()

        df = df.dropna(subset=FEATURES + ["is_correct", "style"]).copy()

        if len(df) == 0:
            print(f"Skipping {base_name}.")
            continue

        df["is_correct"] = df["is_correct"].astype(int)

        styles = sorted(df["style"].unique().tolist())

        print("1) In-style (train/test within the same style)")

        for s in styles:
            sub = df[df["style"] == s].copy()
            if len(sub) < 50:
                print(f"\nStyle {s}: too few rows ({len(sub)}).")
                continue

            try:
                tr, te = train_test_split(
                    sub, test_size=0.25, random_state=RANDOM_STATE, stratify=sub["is_correct"]
                )
            except ValueError as e:
                print(f"\nSkipping Style {s}.")
                continue

            model = fit_detector(tr)
            X_te = te[FEATURES].values
            y_te = te["is_correct"].values.astype(int)
            p = model.predict_proba(X_te)[:, 1]

            res = eval_model(f"Style {s}: train->test", y_te, p)
            print_eval(res)

            master_summary_rows.append({
                "dataset": base_name,
                "eval_type": "In-Style",
                "train_style": s,
                "test_style": s,
                "AUROC": res["AUROC"],
                "AUPRC": res["AUPRC"],
                "Brier": res["Brier"]
            })

        print("2) Cross-style transfer (train on one style, test on another)")

        for train_style in styles:
            train_df = df[df["style"] == train_style].copy()
            if len(train_df) < 50:
                continue

            if len(train_df["is_correct"].unique()) < 2:
                print(f"\nSkipping Train Style {train_style}:")
                continue

            model = fit_detector(train_df)

            for test_style in styles:
                if test_style == train_style:
                    continue
                test_df = df[df["style"] == test_style].copy()
                if len(test_df) < 50:
                    continue

                X_te = test_df[FEATURES].values
                y_te = test_df["is_correct"].values.astype(int)
                p = model.predict_proba(X_te)[:, 1]

                res = eval_model(f"Train {train_style} -> Test {test_style}", y_te, p)
                print_eval(res)

                master_summary_rows.append({
                    "dataset": base_name,
                    "eval_type": "Cross-Style",
                    "train_style": train_style,
                    "test_style": test_style,
                    "AUROC": res["AUROC"],
                    "AUPRC": res["AUPRC"],
                    "Brier": res["Brier"]
                })

    if master_summary_rows:
        summary_df = pd.DataFrame(master_summary_rows)
        summary_df = summary_df.sort_values(by=["dataset", "eval_type", "train_style", "test_style"])

        output_csv = "master_prompt_styles_summary.csv"
        summary_df.to_csv(output_csv, index=False)

        print(f"Saved compiled metrics to: {output_csv}")
    else:
        print("\nNo valid evaluations.")

if __name__ == "__main__":
    main()
