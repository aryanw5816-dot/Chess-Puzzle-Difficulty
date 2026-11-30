"""Step 5: PyTorch MLP on the same features and the same train/val/test split.

Usage:  python 05_pytorch_mlp.py
        python 05_pytorch_mlp.py --sample 50000 --epochs 10   (quick run)
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from common import SEED, load_features, make_splits, print_comparison, regression_metrics, save_result


class MLP(nn.Module):
    def __init__(self, n_in, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--patience", type=int, default=6, help="stop after this many epochs without val improvement")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = pick_device()
    print(f"device: {device}")

    s = make_splits(load_features(sample=args.sample))
    Xtr, Xva, Xte = (s[k].to_numpy(dtype="float32") for k in ("X_train", "X_val", "X_test"))
    ytr, yva, yte = (s[k].to_numpy(dtype="float32") for k in ("y_train", "y_val", "y_test"))

    # Standardize using TRAINING statistics only (no leakage from val/test).
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    y_mu, y_sd = float(ytr.mean()), float(ytr.std())

    def to_t(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    Xtr_t, Xva_t, Xte_t = to_t((Xtr - mu) / sd), to_t((Xva - mu) / sd), to_t((Xte - mu) / sd)
    ytr_t = to_t((ytr - y_mu) / y_sd)

    model = MLP(Xtr.shape[1], hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.HuberLoss()

    def predict(X_t):
        model.eval()
        with torch.no_grad():
            return (model(X_t).cpu().numpy() * y_sd + y_mu)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    history = []
    n = Xtr_t.shape[0]
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_mae = regression_metrics(yva, predict(Xva_t))["mae"]
        history.append((total / n, val_mae))
        print(f"epoch {epoch:>3} | train loss {total / n:.4f} | val MAE {val_mae:.1f}")
        if val_mae < best_val - 1e-3:
            best_val, best_state, bad_epochs = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    torch.save(best_state, "mlp_best.pt")
    m = {f"test_{k}": v for k, v in regression_metrics(yte, predict(Xte_t)).items()}
    m["val_mae"] = best_val
    m["cv_mae"] = None
    save_result("pytorch_mlp", m)
    print(f"\nPyTorch MLP: test MAE {m['test_mae']:.1f} | R2 {m['test_r2']:.3f} | {time.time() - t0:.0f}s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot([h[1] for h in history], marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Validation MAE (rating points)")
        plt.title("MLP validation error")
        plt.tight_layout()
        plt.savefig("mlp_training_curve.png", dpi=150)
        print("Saved mlp_training_curve.png")
    except ImportError:
        pass

    print_comparison()


if __name__ == "__main__":
    main()
