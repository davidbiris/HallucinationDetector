import os
import ast
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score

RANDOM_STATE = 42

ML_MODELS = {
    "lr": LogisticRegression(max_iter=4000),
    "svc": SVC(probability=True, random_state=RANDOM_STATE),
    "rf": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "gbc": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "mlp": MLPClassifier(max_iter=1000, random_state=RANDOM_STATE)
}

def eval_predictions(name, y_true, p_correct):
    auroc = roc_auc_score(y_true, p_correct)
    auprc = average_precision_score(y_true, p_correct)
    brier = brier_score_loss(y_true, p_correct)
    y_hat = (p_correct >= 0.5).astype(int)
    acc_05 = accuracy_score(y_true, y_hat)

    print(f"\n{'-'*60}")
    print(f"{name.upper()}")
    print(f"{'-'*60}")
    print(f"AUROC   : {auroc:.3f}")
    print(f"AUPRC   : {auprc:.3f}")
    print(f"Brier   : {brier:.3f}")
    print(f"Acc@0.5 : {acc_05:.3f}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate Deep Layer Data")
    parser.add_argument("--quantize", type=str, choices=["none", "4bit"], default="4bit")
    args = parser.parse_args()

    csv_path = f"qwen_{args.quantize}_deep_features.csv"
    npz_path = f"qwen_{args.quantize}_deep_hidden_states.npz"


    try:
        df = pd.read_csv(csv_path)
        npz_file = np.load(npz_path)
        hidden_states_3d = npz_file["hidden_states"]
    except Exception as e:
        print(f"Error loading files: {e}. Make sure you ran the extraction script first!")
        return

    df["is_correct"] = df["is_correct"].astype(int)
    y = df["is_correct"].values

    print(f"Loaded {len(df)} instances.")
    base_acc = max(y.mean(), 1 - y.mean())
    print(f"Base accuracy (always guess majority): {base_acc:.3f}")

    entropies_list = df["attention_entropies_timeline"].apply(ast.literal_eval).tolist()
    norms_list = df["hidden_l2_norms_timeline"].apply(ast.literal_eval).tolist()

    X_entropies = np.array(entropies_list)
    X_norms = np.array(norms_list)

    X_tab = np.hstack((X_entropies, X_norms))

    print(f"Original hidden states shape: {hidden_states_3d.shape}")
    X_hid_flat = hidden_states_3d.reshape(hidden_states_3d.shape[0], -1)
    print(f"Flattened hidden states shape: {X_hid_flat.shape}")

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    y_train, y_test = y[train_idx], y[test_idx]

    X_tab_train, X_tab_test = X_tab[train_idx], X_tab[test_idx]
    X_hid_train, X_hid_test = X_hid_flat[train_idx], X_hid_flat[test_idx]

    PCA_DIMENSIONS = 200
    pca = PCA(n_components=PCA_DIMENSIONS, random_state=RANDOM_STATE)

    X_hid_train_pca = pca.fit_transform(X_hid_train)
    X_hid_test_pca = pca.transform(X_hid_test)

    X_train_fused = np.hstack((X_tab_train, X_hid_train_pca))
    X_test_fused = np.hstack((X_tab_test, X_hid_test_pca))


    for model_key, model in ML_MODELS.items():
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", model),
        ])

        clf.fit(X_train_fused, y_train)
        p_correct = clf.predict_proba(X_test_fused)[:, 1]

        eval_predictions(f"Detector ({model_key}) - {args.quantize.upper()}", y_test, p_correct)

if __name__ == "__main__":
    main()
