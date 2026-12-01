import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

class SAPLMAClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_saplma(X_train, y_train, X_test, y_test, seed: int, epochs: int = 5):
    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = X_train.shape[1]
    model = SAPLMAClassifier(input_dim)

    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.BCELoss()

    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    X_te = torch.tensor(X_test, dtype=torch.float32)
    y_te_np = y_test

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        preds = model(X_tr)
        loss = criterion(preds, y_tr)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        sigmoid_out = model(X_te).numpy()

    predicted_labels = (sigmoid_out >= 0.5).astype(int)
    accuracy = accuracy_score(y_te_np, predicted_labels)
    auc = roc_auc_score(y_te_np, sigmoid_out)
    return accuracy, auc, sigmoid_out

df = pd.read_csv("qwen_none_deep_features.csv")
npz = np.load("qwen_none_deep_hidden_states.npz")
hidden_states = npz["hidden_states"]
y = df["is_correct"].astype(int).values

N, num_layers, hidden_dim = hidden_states.shape
print(f"Samples: {N}  |  Layers: {num_layers}  |  Hidden dim: {hidden_dim}\n")


layer_indices = {
    "last":             num_layers - 1,
    f"layer-{num_layers - 4}":  num_layers - 4 - 1,
    f"layer-{num_layers - 8}":  num_layers - 8 - 1,
    f"layer-{num_layers - 12}": num_layers - 12 - 1,
    "middle":           num_layers // 2 - 1,
}

layer_indices = {k: v for k, v in layer_indices.items() if 0 <= v < num_layers}

train_idx, test_idx = train_test_split(
    np.arange(N), test_size=0.25, random_state=42, stratify=y
)

NUM_RUNS = 3
SEEDS = [0, 1, 2]

print(f"{'Layer':<20} {'Acc (mean±std)':<20} {'AUC (mean±std)':<20}")
print("-" * 60)

for layer_name, layer_idx in layer_indices.items():
    X_layer = hidden_states[:, layer_idx, :]
    X_train = X_layer[train_idx]
    X_test = X_layer[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    accs, aucs = [], []
    for seed in SEEDS:
        acc, auc, _ = train_saplma(X_train, y_train, X_test, y_test, seed=seed)
        accs.append(acc)
        aucs.append(auc)

    mean_acc, std_acc = np.mean(accs), np.std(accs)
    mean_auc, std_auc = np.mean(aucs), np.std(aucs)
    print(f"{layer_name:<20} {mean_acc:.4f} ± {std_acc:.4f}    {mean_auc:.4f} ± {std_auc:.4f}")

print("\nDone")
