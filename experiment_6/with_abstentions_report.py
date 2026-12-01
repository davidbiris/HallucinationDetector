import os
import glob
import pandas as pd
import numpy as np

FILE_PATTERN = "prompt_styles_dataset_*.csv"
FILTER_PARSE_OK = True

def summarize_style(g):
    n = len(g)
    abst = (g["label_answer"] == "IDK")
    answered = ~abst

    abstain_rate = abst.mean()
    coverage = answered.mean()

    acc_strict = g["is_correct"].mean()

    if answered.sum() > 0:
        acc_answered = g.loc[answered, "is_correct"].mean()
        risk_answered = 1.0 - acc_answered
    else:
        acc_answered = np.nan
        risk_answered = np.nan

    return pd.Series({
        "n": n,
        "abstain_rate": abstain_rate,
        "coverage": coverage,
        "acc_strict(IDK=wrong)": acc_strict,
        "acc_answered": acc_answered,
        "risk_answered": risk_answered,
        "avg_self_conf": g["self_conf"].mean(),
        "avg_internal_conf": g["internal_conf"].mean(),
    })

def main():
    target_files = glob.glob(FILE_PATTERN)

    if not target_files:
        print(f"Could not find any files.")
        return

    master_summaries = []

    for file_path in target_files:
        base_name = os.path.basename(file_path).replace("prompt_styles_dataset_", "").replace(".csv", "")
        if not base_name:
            base_name = "default_dataset"

        print("\n" + "="*90)
        print(f"STYLE METRICS FOR: {base_name.upper()}")
        print("="*90)

        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

        if FILTER_PARSE_OK and "parse_ok" in df.columns:
            df = df[df["parse_ok"] == 1].copy()

        if len(df) == 0:
            print(f"Skipping {base_name}.")
            continue

        summary = df.groupby("style").apply(summarize_style).reset_index()

        summary.insert(0, "dataset", base_name)

        print(summary.to_string(index=False))

        master_summaries.append(summary)

    if master_summaries:
        master_df = pd.concat(master_summaries, ignore_index=True)

        master_df = master_df.sort_values(by=["dataset", "style"])

        output_csv = "master_prompt_styles_metrics_summary.csv"
        master_df.to_csv(output_csv, index=False)

        print(f"\nSaved metrics to: {output_csv}")
    else:
        print("\nNo master summary generated.")

if __name__ == "__main__":
    main()
