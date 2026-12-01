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

CSV_PATH = "qwen_whitebox_features.csv"
NPZ_PATH = "qwen_hidden_states.npz"
RANDOM_STATE = 42

TABULAR_FEATURES = [
    "attention_entropy",
    "hidden_l2_norm"
]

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
    try:
        df = pd.read_csv(CSV_PATH)
        npz_file = np.load(NPZ_PATH)
        hidden_states = npz_file["hidden_states"]
    except Exception as e:
        print(f"Error {e}.")
        return

    df["is_correct"] = df["is_correct"].astype(int)
    y = df["is_correct"].values

    print(f"Loaded {len(df)} instances.")
    base_acc = max(y.mean(), 1 - y.mean())
    print(f"Base accuracy (always guess majority): {base_acc:.3f}")

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    y_train, y_test = y[train_idx], y[test_idx]

    X_tab_train = df.loc[train_idx, TABULAR_FEATURES].values
    X_tab_test = df.loc[test_idx, TABULAR_FEATURES].values

    X_hid_train = hidden_states[train_idx]
    X_hid_test = hidden_states[test_idx]

    print("\nApplying PCA to compress hidden states from 3584 -> 32 dimensions...")
    pca = PCA(n_components=32, random_state=RANDOM_STATE)

    X_hid_train_pca = pca.fit_transform(X_hid_train)
    X_hid_test_pca = pca.transform(X_hid_test)

    X_train_fused = np.hstack((X_tab_train, X_hid_train_pca))
    X_test_fused = np.hstack((X_tab_test, X_hid_test_pca))

    print(f"Final fused feature vector size: {X_train_fused.shape[1]} dimensions.")

    for model_key, model in ML_MODELS.items():
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", model),
        ])

        clf.fit(X_train_fused, y_train)

        p_correct = clf.predict_proba(X_test_fused)[:, 1]

        eval_predictions(f"Qwen Detector ({model_key})", y_test, p_correct)

if __name__ == "__main__":
    main()
