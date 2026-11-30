"""Step 2: exploratory SQL. Also builds the puzzle_themes table used later.

Read the output and write down 3 things that surprise you; they go in your README.
"""
import pandas as pd

from common import ensure_themes_table, get_conn

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

QUERIES = {
    "Overview": """
        SELECT COUNT(*) AS puzzles,
               MIN(rating) AS min_rating, MAX(rating) AS max_rating,
               ROUND(AVG(rating), 1) AS mean_rating
        FROM puzzles
    """,

    "Rating distribution (200-point buckets)": """
        SELECT (rating / 200) * 200 AS bucket, COUNT(*) AS puzzles
        FROM puzzles
        GROUP BY bucket
        ORDER BY bucket
    """,

    "Hardest themes (window function RANK, themes with >= 1000 puzzles)": """
        SELECT theme, n, avg_rating,
               RANK() OVER (ORDER BY avg_rating DESC) AS difficulty_rank
        FROM (
            SELECT t.theme, COUNT(*) AS n, ROUND(AVG(p.rating), 0) AS avg_rating
            FROM puzzle_themes t
            JOIN puzzles p ON p.puzzle_id = t.puzzle_id
            GROUP BY t.theme
            HAVING COUNT(*) >= 1000
        )
        ORDER BY difficulty_rank
        LIMIT 15
    """,

    "Rating vs. solution length": """
        SELECT (LENGTH(moves) - LENGTH(REPLACE(moves, ' ', '')) + 1) AS n_moves,
               COUNT(*) AS puzzles,
               ROUND(AVG(rating), 0) AS avg_rating
        FROM puzzles
        GROUP BY n_moves
        ORDER BY n_moves
    """,

    "Why popularity / nb_plays must NOT be features (NTILE quartiles by rating)": """
        SELECT quartile,
               MIN(rating) AS min_rating, MAX(rating) AS max_rating,
               ROUND(AVG(nb_plays), 0) AS avg_plays,
               ROUND(AVG(popularity), 1) AS avg_popularity
        FROM (
            SELECT rating, nb_plays, popularity,
                   NTILE(4) OVER (ORDER BY rating) AS quartile
            FROM puzzles
        )
        GROUP BY quartile
        ORDER BY quartile
    """,
}


def main():
    con = get_conn()
    print("Building puzzle_themes table (one row per puzzle-theme pair) if needed ...")
    ensure_themes_table(con)
    for title, sql in QUERIES.items():
        print(f"\n=== {title} ===")
        print(pd.read_sql(sql, con).to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
