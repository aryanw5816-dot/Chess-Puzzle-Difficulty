"""Step 3: build the feature table.

SQL builds: solution length + one 0/1 flag per common theme.
python-chess builds: board features from the FEN, from the point of view of the side
that must solve the puzzle.

Scope note: the target is puzzle *difficulty* given the puzzle's content (position,
solution, theme tags). Popularity, nb_plays and rating_deviation are deliberately NOT
used: they are measured from how players performed on the puzzle, so they would leak
the answer.
"""
import re

import chess
import pandas as pd

from common import ensure_themes_table, get_conn

# These tags are just a binned version of solution length, which n_moves already covers.
LENGTH_THEMES = {"oneMove", "short", "long", "veryLong"}
PIECES = {chess.PAWN: ("p", 1), chess.KNIGHT: ("n", 3), chess.BISHOP: ("b", 3),
          chess.ROOK: ("r", 5), chess.QUEEN: ("q", 9)}


def top_themes(con, min_count):
    rows = con.execute(
        "SELECT theme, COUNT(*) FROM puzzle_themes GROUP BY theme HAVING COUNT(*) >= ? "
        "ORDER BY COUNT(*) DESC", (min_count,)
    ).fetchall()
    themes = [t for t, _ in rows if t not in LENGTH_THEMES]
    for t in themes:  # theme names are interpolated into SQL below, so validate them
        assert re.fullmatch(r"[A-Za-z0-9]+", t), f"unexpected theme name: {t}"
    return themes


def board_features(fen, moves_str):
    """Features of the position the solver actually sees (after the opponent's first move)."""
    uci = moves_str.split()
    board = chess.Board(fen)
    first = chess.Move.from_uci(uci[0])
    opp_first_capture = int(board.is_capture(first))
    board.push(first)

    me = board.turn
    f = {"white_to_move": int(me == chess.WHITE), "opp_first_move_capture": opp_first_capture}
    my_mat = their_mat = 0
    for piece_type, (name, value) in PIECES.items():
        mine = len(board.pieces(piece_type, me))
        theirs = len(board.pieces(piece_type, not me))
        f[f"mine_{name}"], f[f"theirs_{name}"] = mine, theirs
        my_mat += value * mine
        their_mat += value * theirs
    f["material_balance"] = my_mat - their_mat
    f["total_material"] = my_mat + their_mat
    f["n_pieces"] = len(board.piece_map())
    f["n_legal_moves"] = board.legal_moves.count()
    f["in_check"] = int(board.is_check())
    f["fullmove"] = board.fullmove_number

    captures = checks = promos = 0
    for i, u in enumerate(uci[1:]):
        mv = chess.Move.from_uci(u)
        if i % 2 == 0:  # solver's moves (uci[1], uci[3], ...)
            captures += int(board.is_capture(mv))
            checks += int(board.gives_check(mv))
            promos += int(mv.promotion is not None)
        board.push(mv)
    f["solver_captures"], f["solver_checks"], f["solver_promotions"] = captures, checks, promos
    return f


def main():
    con = get_conn()
    ensure_themes_table(con)
    n_puzzles = con.execute("SELECT COUNT(*) FROM puzzles").fetchone()[0]
    themes = top_themes(con, min_count=max(100, int(0.002 * n_puzzles)))
    print(f"{len(themes)} theme flags kept (of the most common themes)")

    flags = ",\n  ".join(
        f"(instr(' ' || themes || ' ', ' {t} ') > 0) AS theme_{t}" for t in themes
    )
    sql = f"""
        SELECT puzzle_id, fen, moves, rating,
               (LENGTH(moves) - LENGTH(REPLACE(moves, ' ', '')) + 1) AS n_moves,
               (LENGTH(themes) - LENGTH(REPLACE(themes, ' ', '')) + 1) AS n_themes,
               {flags}
        FROM puzzles
    """
    base = pd.read_sql(sql, con)
    print(f"SQL feature query returned {len(base):,} rows x {base.shape[1]} columns")

    rows, bad = [], []
    for i, (fen, mv) in enumerate(zip(base["fen"], base["moves"])):
        try:
            rows.append(board_features(fen, mv))
        except (ValueError, AssertionError):
            rows.append(None)
            bad.append(i)
        if (i + 1) % 50_000 == 0:
            print(f"  parsed {i + 1:,} positions")

    if bad:
        print(f"Dropping {len(bad)} puzzles that could not be parsed")
    keep = [i for i in range(len(rows)) if rows[i] is not None]
    board_df = pd.DataFrame([rows[i] for i in keep])
    out = pd.concat([base.iloc[keep].reset_index(drop=True), board_df], axis=1)

    out.to_sql("features", con, if_exists="replace", index=False)
    con.commit()
    n_feat = out.shape[1] - 4
    print(f"Wrote table 'features': {len(out):,} rows, {n_feat} numeric features")
    con.close()


if __name__ == "__main__":
    main()
