# Predicting Chess Puzzle Difficulty

Predict a Lichess puzzle's difficulty rating from its position, solution, and theme tags,
using SQL (SQLite), scikit-learn, and PyTorch.

**Data:** Lichess open puzzle database (https://database.lichess.org/#puzzles), CC0.
Sample of **300,000** puzzles drawn at random with a fixed seed.

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 1 | `01_load_to_sqlite.py` | Samples the puzzle CSV into a SQLite database |
| 2 | `02_explore.py` | SQL exploration (recursive CTE to split themes, window functions RANK/NTILE) |
| 3 | `03_build_features.py` | SQL builds theme flags and solution length; python-chess builds board features |
| 4 | `04_sklearn_models.py` | Mean baseline, Ridge, Random Forest, Gradient Boosting, with CV |
| 5 | `05_pytorch_mlp.py` | MLP with early stopping, same split as step 4 |

## Setup and run
```bash
pip install -r requirements.txt
curl -O https://database.lichess.org/lichess_db_puzzle.csv.zst
python 01_load_to_sqlite.py --csv lichess_db_puzzle.csv.zst --n 300000
python 02_explore.py
python 03_build_features.py
python 04_sklearn_models.py
python 05_pytorch_mlp.py
```
Add `--sample 50000` to steps 4 and 5 for a quick trial run.

## Design decisions
- **No leakage:** `popularity`, `nb_plays`, and `rating_deviation` are excluded because they
  are measured from how players performed on the puzzle. (See the NTILE query in step 2.)
- **Features are from the solver's perspective:** the first move in the data is the
  opponent's, so the board is advanced one move before counting pieces ("mine" vs "theirs").
- **Same split for every model** (70/15/15, fixed seed). Scaling statistics for the MLP come
  from the training set only. The test set is touched once per model.
- **Length tags** (`short`, `long`, ...) are dropped because they only re-encode solution length.

## Results

| Model | Test MAE | Test R² |
|---|---|---|
| Mean baseline | 454.7 |0.000 |
| Ridge | 304.5 | 0.517 |
| Random forest | 276.8 | 0.591 |
| Gradient boosting | 276.0 | 0.597 |
| PyTorch MLP | 274.2 | 0.597 |

Top features: <img width="1050" height="750" alt="image" src="https://github.com/user-attachments/assets/34df8399-ee77-4921-9455-bc6a337c03b4" />


## Limitations
- Theme tags come from the solution itself.
- Used 300,000 of about 6 million puzzles.
- About 40% of the variance is unexplained.
