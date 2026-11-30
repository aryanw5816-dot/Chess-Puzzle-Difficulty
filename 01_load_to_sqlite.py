"""Step 1: load a random sample of the Lichess puzzle database into SQLite.

Usage:
    python 01_load_to_sqlite.py --csv lichess_db_puzzle.csv.zst --n 300000
Accepts either the .csv.zst download directly (needs `zstandard`) or an unzipped .csv.
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from common import DB_PATH, SEED

KEEP = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes"]
RENAME = {
    "PuzzleId": "puzzle_id", "FEN": "fen", "Moves": "moves", "Rating": "rating",
    "RatingDeviation": "rating_deviation", "Popularity": "popularity",
    "NbPlays": "nb_plays", "Themes": "themes",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="path to lichess_db_puzzle.csv or .csv.zst")
    ap.add_argument("--n", type=int, default=300_000, help="number of puzzles to sample")
    ap.add_argument("--db", default=DB_PATH)
    args = ap.parse_args()

    print(f"Reading {args.csv} ...")
    df = pd.read_csv(args.csv, usecols=KEEP).rename(columns=RENAME)
    print(f"  full file: {len(df):,} puzzles")

    df = df.dropna(subset=["fen", "moves", "rating", "themes"])
    df = df.sample(n=min(args.n, len(df)), random_state=SEED)
    print(f"  sampled:   {len(df):,} puzzles")

    if Path(args.db).exists():
        Path(args.db).unlink()  # start clean so reruns don't mix old tables
    con = sqlite3.connect(args.db)
    df.to_sql("puzzles", con, index=False)
    con.execute("CREATE UNIQUE INDEX idx_puzzles_id ON puzzles(puzzle_id)")
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM puzzles").fetchone()[0]
    print(f"Wrote table 'puzzles' with {n:,} rows to {args.db}")
    con.close()


if __name__ == "__main__":
    main()
