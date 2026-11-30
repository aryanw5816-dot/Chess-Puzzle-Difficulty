"""Step 4: scikit-learn baselines. Predict puzzle rating from the features.

Usage:  python 04_sklearn_models.py            (full data)
        python 04_sklearn_models.py --sample 50000   (quick run)
"""
import argparse
import time

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, load_features, make_splits, print_comparison, regression_metrics, save_result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="use only N puzzles (for quick tests)")
    ap.add_argument("--cv", type=int, default=3, help="CV folds on the training set (0 to skip)")
    args = ap.parse_args()

    s = make_splits(load_features(sample=args.sample))
    print(f"train {len(s['X_train']):,} | val {len(s['X_val']):,} | test {len(s['X_test']):,} "
          f"| {len(s['feature_cols'])} features")

    models = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=10, n_jobs=-1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, early_stopping=True, random_state=SEED),
    }

    fitted = {}
    for name, model in models.items():
        t0 = time.time()
        cv_mae = None
        if args.cv and name != "mean_baseline":
            scores = cross_val_score(model, s["X_train"], s["y_train"], cv=args.cv,
                                     scoring="neg_mean_absolute_error")
            cv_mae = float(-scores.mean())
        model.fit(s["X_train"], s["y_train"])
        fitted[name] = model
        m = {f"test_{k}": v for k, v in regression_metrics(s["y_test"], model.predict(s["X_test"])).items()}
        m["val_mae"] = regression_metrics(s["y_val"], model.predict(s["X_val"]))["mae"]
        m["cv_mae"] = cv_mae
        save_result(name, m)
        print(f"{name:<26} test MAE {m['test_mae']:.1f} | R2 {m['test_r2']:.3f} | {time.time() - t0:.0f}s")

    # Which features matter? Permutation importance on validation data (not test).
    best = fitted["hist_gradient_boosting"]
    n = min(20_000, len(s["X_val"]))
    Xv, yv = s["X_val"].iloc[:n], s["y_val"].iloc[:n]
    imp = permutation_importance(best, Xv, yv, n_repeats=3, random_state=SEED,
                                 scoring="neg_mean_absolute_error")
    order = np.argsort(imp.importances_mean)[::-1][:15]
    print("\nTop 15 features (increase in MAE when the feature is shuffled):")
    for i in order:
        print(f"  {s['feature_cols'][i]:<28}{imp.importances_mean[i]:>8.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 5))
        names = [s["feature_cols"][i] for i in order][::-1]
        plt.barh(names, imp.importances_mean[order][::-1])
        plt.xlabel("Increase in validation MAE when shuffled")
        plt.title("Gradient boosting: top features")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        print("Saved feature_importance.png")
    except ImportError:
        pass

    print_comparison()


if __name__ == "__main__":
    main()
