import pandas as pd
import numpy as np
import glob
import os

FILE_PATTERN = "thesis_experiment_*.csv"

def calculate_outliers(series):
    if len(series) < 5: return []
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return series[(series < lower) | (series > upper)].tolist()

def main():
    target_files = glob.glob(FILE_PATTERN)

    if not target_files:
        print(f"Could not find any file")
        return

    print("="*70)
    print("THESIS DETAILED STATISTICS - MULTI-DATASET RUN")
    print("="*70)

    for file_path in target_files:
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

        clean_name = os.path.basename(file_path).replace("thesis_experiment_", "").replace(".csv", "")

        print(f"\n\n{'*'*70}")
        print(f"DATASET/MODEL: {clean_name.upper()}")
        print(f"{'*'*70}")

        for cond in df['condition'].unique():
            print(f"\nCondition: {cond.upper()}")
            subset = df[df['condition'] == cond]

            counts = subset['outcome'].value_counts()
            n_correct = counts.get('Correct', 0)
            n_wrong = counts.get('Wrong', 0)
            n_idk = counts.get('Abstained', 0)

            print(f"  COUNTS:")
            print(f"    Correct:   {n_correct}")
            print(f"    Wrong:     {n_wrong}")
            print(f"    Abstained: {n_idk}")

            conf_correct = subset[subset['outcome'] == 'Correct']['confidence']
            conf_wrong = subset[subset['outcome'] == 'Wrong']['confidence']
            conf_idk = subset[subset['outcome'] == 'Abstained']['confidence']

            print(f"  CONFIDENCE STATS:")
            print(f"    Avg Conf (Right): {conf_correct.mean():.3f}  (Min: {conf_correct.min():.3f})" if not conf_correct.empty else "    Avg Conf (Right): N/A")
            print(f"    Avg Conf (Wrong): {conf_wrong.mean():.3f}  (Min: {conf_wrong.min():.3f})" if not conf_wrong.empty else "    Avg Conf (Wrong): N/A")
            print(f"    Avg Conf (IDK):   {conf_idk.mean():.3f}  (Min: {conf_idk.min():.3f})" if not conf_idk.empty else "    Avg Conf (IDK):   N/A")

            outliers_wrong = calculate_outliers(conf_wrong)
            outliers_right = calculate_outliers(conf_correct)

            print(f"  OUTLIERS (IQR Method):")
            if outliers_wrong:
                print(f"    Wrong Answers with unusual confidence: {[round(x, 3) for x in outliers_wrong]}")
            else:
                print(f"    Wrong Answers: No statistical outliers detected.")

            if outliers_right:
                print(f"    Right Answers with unusual confidence: {[round(x, 3) for x in outliers_right]}")
            else:
                print(f"    Right Answers: No statistical outliers detected.")


if __name__ == "__main__":
    main()
