import os
import glob
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FILE_PATTERN = "../experiment_4/hallucination_detector_dataset_*.csv"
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

def fit_detector(train_df):
    X_train = train_df[FEATURES_ALL].values
    y_train = train_df["is_correct"].values.astype(int)

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=4000))
    ])
    clf.fit(X_train, y_train)
    return clf

def apply_policy(p_correct, y_true, threshold):
    answer_mask = (p_correct >= threshold)
    n = len(y_true)
    answered = answer_mask.sum()
    abstained = n - answered

    if answered > 0:
        y_ans = y_true[answer_mask]
        acc = y_ans.mean()
        wrong_rate = 1.0 - acc
    else:
        acc = np.nan
        wrong_rate = np.nan

    coverage = answered / n
    abstain_rate = abstained / n
    return coverage, acc, wrong_rate, abstain_rate, answer_mask

def total_cost(y_true, answer_mask, C_wrong, C_abstain):
    y_true = y_true.astype(int)
    abstained = ~answer_mask
    answered = answer_mask
    wrong_answered = answered & (y_true == 0)

    cost = (
        abstained.sum() * C_abstain
        + wrong_answered.sum() * C_wrong
    )
    return cost / len(y_true)

def main():
    target_files = glob.glob(FILE_PATTERN)

    if not target_files:
        print(f"Could not find any files")
        return

    master_closed_form = []
    master_brute_force = []

    scenarios = [
        {"name": "Low-stakes chat", "C_wrong": 2, "C_abstain": 1},
        {"name": "General assistant", "C_wrong": 5, "C_abstain": 1},
        {"name": "High-stakes domain", "C_wrong": 20, "C_abstain": 1},
        {"name": "Abstain is expensive", "C_wrong": 5, "C_abstain": 3},
    ]

    for file_path in target_files:
        base_name = os.path.basename(file_path).replace("hallucination_detector_dataset_", "").replace(".csv", "")
        if not base_name:
            base_name = "default_dataset"

        print("\n" + "="*90)
        print(f"COST ANALYSIS FOR: {base_name.upper()}")
        print("="*90)

        df = pd.read_csv(file_path)

        if FILTER_PARSE_OK and "parse_ok" in df.columns:
            df = df[df["parse_ok"] == 1].copy()

        needed_cols = FEATURES_ALL + ["is_correct"]
        df = df.dropna(subset=needed_cols).copy()

        if len(df) < 10:
            print(f"Skipping {base_name}: Not enough valid rows.")
            continue

        df["is_correct"] = df["is_correct"].astype(int)

        try:
            train_df, test_df = train_test_split(
                df, test_size=0.25, random_state=RANDOM_STATE, stratify=df["is_correct"]
            )
        except ValueError as e:
            print(f"Skipping {base_name}: Error during split (likely only one class present).")
            continue

        detector = fit_detector(train_df)

        X_test = test_df[FEATURES_ALL].values
        y_test = test_df["is_correct"].values.astype(int)

        p = detector.predict_proba(X_test)[:, 1]
        auroc = roc_auc_score(y_test, p)
        base_acc = y_test.mean()

        print(f"Detector AUROC: {auroc:.3f}")
        print(f"Base model accuracy on test: {base_acc:.3f} (risk={1-base_acc:.3f})")

        for sc in scenarios:
            Cw = sc["C_wrong"]
            Ca = sc["C_abstain"]

            t = 1.0 - (Ca / Cw)
            t = float(np.clip(t, 0.0, 1.0))

            coverage, acc, wrong_rate, abst_rate, mask = apply_policy(p, y_test, t)
            avg_cost = total_cost(y_test, mask, Cw, Ca)

            master_closed_form.append({
                "dataset": base_name,
                "scenario": sc["name"],
                "C_wrong": Cw,
                "C_abstain": Ca,
                "threshold_t": t,
                "coverage": coverage,
                "abstain_rate": abst_rate,
                "acc_on_answered": acc,
                "wrong_rate_on_answered": wrong_rate,
                "avg_cost_per_q": avg_cost,
            })

        grid = np.linspace(0, 1, 201)
        for sc in scenarios:
            Cw = sc["C_wrong"]
            Ca = sc["C_abstain"]

            best = None
            for t in grid:
                _, _, _, _, mask = apply_policy(p, y_test, t)
                c = total_cost(y_test, mask, Cw, Ca)
                if best is None or c < best["avg_cost_per_q"]:
                    coverage, acc, wrong_rate, abst_rate, _ = apply_policy(p, y_test, t)
                    best = {
                        "dataset": base_name,
                        "scenario": sc["name"],
                        "C_wrong": Cw,
                        "C_abstain": Ca,
                        "best_t": float(t),
                        "coverage": coverage,
                        "abstain_rate": abst_rate,
                        "acc_on_answered": acc,
                        "wrong_rate_on_answered": wrong_rate,
                        "avg_cost_per_q": float(c),
                    }
            master_brute_force.append(best)

    if master_closed_form:
        df_closed = pd.DataFrame(master_closed_form)
        df_brute = pd.DataFrame(master_brute_force)

        df_closed.to_csv("master_cost_policy_closed_form.csv", index=False)
        df_brute.to_csv("master_cost_policy_brute_force.csv", index=False)

        print("\n" + "="*90)
        print("MASTER SUMMARY: CLOSED-FORM POLICIES")
        print("="*90)
        print(df_closed.to_string(index=False))

        print("\n" + "="*90)
        print("MASTER SUMMARY: BRUTE-FORCE OPTIMAL POLICIES")
        print("="*90)
        print(df_brute.to_string(index=False))

        print("\nData saved to 'master_cost_policy_closed_form.csv' and 'master_cost_policy_brute_force.csv'.")
    else:
        print("No valid datasets processed.")

if __name__ == "__main__":
    main()
