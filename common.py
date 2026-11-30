"""Shared helpers: database access, train/val/test split, metrics, results log."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DB_PATH = "puzzles.db"
RESULTS_PATH = "results.json"
SEED = 42
NON_FEATURES = ["puzzle_id", "fen", "moves", "rating"]

# Splits each puzzle's space-separated Themes string into one row per (puzzle, theme).
# A recursive CTE is used because SQLite has no built-in string-split function.
BUILD_THEMES_TABLE_SQL = """
CREATE TABLE puzzle_themes AS
WITH RECURSIVE split(puzzle_id, theme, rest) AS (
    SELECT puzzle_id, '', themes || ' ' FROM puzzles
    UNION ALL
    SELECT puzzle_id,
           substr(rest, 1, instr(rest, ' ') - 1),
           substr(rest, instr(rest, ' ') + 1)
    FROM split
    WHERE rest <> ''
)
SELECT puzzle_id, theme FROM split WHERE theme <> ''
"""


def get_conn(db_path=DB_PATH):
    if not Path(db_path).exists():
        raise SystemExit(f"{db_path} not found. Run 01_load_to_sqlite.py first.")
    return sqlite3.connect(db_path)


def ensure_themes_table(con):
    exists = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='puzzle_themes'"
    ).fetchone()
    if not exists:
        con.execute(BUILD_THEMES_TABLE_SQL)
        con.execute("CREATE INDEX idx_themes_theme ON puzzle_themes(theme)")
        con.commit()


def load_features(db_path=DB_PATH, sample=None):
    con = get_conn(db_path)
    df = pd.read_sql("SELECT * FROM features", con)
    con.close()
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=SEED)
    return df


def make_splits(df):
    """70/15/15 train/val/test split. Every script uses the same seed, so every
    model is evaluated on exactly the same held-out test puzzles."""
    feature_cols = [c for c in df.columns if c not in NON_FEATURES]
    X = df[feature_cols].astype("float32")
    y = df["rating"].astype("float32")
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED)
    return {
        "feature_cols": feature_cols,
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": 1.0 - ss_res / ss_tot,
    }


def save_result(name, metrics, path=RESULTS_PATH):
    results = {}
    if Path(path).exists():
        results = json.loads(Path(path).read_text())
    results[name] = metrics
    Path(path).write_text(json.dumps(results, indent=2))


def print_comparison(path=RESULTS_PATH):
    if not Path(path).exists():
        return
    results = json.loads(Path(path).read_text())
    print(f"\n{'Model':<28}{'Test MAE':>10}{'Test RMSE':>11}{'Test R2':>9}{'CV MAE':>9}")
    print("-" * 67)
    for name, m in sorted(results.items(), key=lambda kv: kv[1]["test_mae"]):
        cv = f"{m['cv_mae']:.1f}" if m.get("cv_mae") is not None else "-"
        print(f"{name:<28}{m['test_mae']:>10.1f}{m['test_rmse']:>11.1f}{m['test_r2']:>9.3f}{cv:>9}")
