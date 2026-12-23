"""EDA: six simple analyses using pandas and numpy."""
import json
import os
import sqlite3

import numpy as np
import pandas as pd

from config import MIN_TITLES_PER_STUDIO, OUTPUT_FOLDER, SEASON_NUMBER
from load import TABLE_NAME


def run_eda(db_path: str) -> None:
    """Read the database and print the analyses. Also saves a json summary."""
    connection = sqlite3.connect(db_path)
    df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", connection)
    connection.close()

    if df.empty:
        print("No data in the database, EDA skipped.")
        return

    summary = {}   # saved to json at the end

    # ---------- 0. Look at the data ----------
    print("\n===== DATA OVERVIEW =====")
    print("DataFrame shape:", df.shape)
    print(df["mean"].describe())

    scores = df["mean"].dropna().to_numpy()   # numpy array of all scores
    print("\nNumPy scores -> ndim:", scores.ndim, "| shape:", scores.shape)
    print("Sum of scores:", round(float(np.sum(scores)), 2))
    print("Mean score   :", round(float(np.mean(scores)), 3))

    # ufuncs work on the whole array at once
    differences = np.subtract(scores, np.mean(scores))
    std = np.sqrt(np.mean(np.square(differences)))
    high_flags = np.greater_equal(scores, 8.0)
    print("Standard deviation:", round(float(std), 3))
    print("Number of scores >= 8:", int(np.sum(high_flags)))

    # basic indexing makes a VIEW, .copy() makes a real COPY
    first_five_view = scores[:5]
    first_five_copy = scores[:5].copy()
    print("First 5 scores (view):", first_five_view)
    print("View shares memory:", np.shares_memory(scores, first_five_view),
          "| Copy shares memory:", np.shares_memory(scores, first_five_copy))

    summary["total_rows"] = int(df.shape[0])
    summary["mean_score"] = round(float(np.mean(scores)), 3)

    # ---------- 1. Average score by season ----------
    print("\n===== 1. AVERAGE SCORE BY SEASON =====")
    df["season_number"] = df["season"].map(SEASON_NUMBER)
    by_season = df.groupby(["year", "season_number", "season_year"])["mean"].mean()
    by_season = by_season.reset_index().sort_values(["year", "season_number"])
    print(by_season[["season_year", "mean"]].round(3).to_string(index=False))
    summary["average_by_season"] = {
        row["season_year"]: round(row["mean"], 3) for _, row in by_season.iterrows()
    }

    # ---------- 2. Winter vs Summer ----------
    print("\n===== 2. WINTER vs SUMMER =====")
    season_array = df["season"].to_numpy()
    mean_array = df["mean"].to_numpy()
    winter = mean_array[(season_array == "winter") & ~np.isnan(mean_array)]   # boolean indexing
    summer = mean_array[(season_array == "summer") & ~np.isnan(mean_array)]
    if len(winter) > 0 and len(summer) > 0:
        print("Winter mean:", round(float(np.mean(winter)), 3))
        print("Summer mean:", round(float(np.mean(summer)), 3))
        summary["winter_mean"] = round(float(np.mean(winter)), 3)
        summary["summer_mean"] = round(float(np.mean(summer)), 3)
    else:
        print("Winter or Summer is not in the data (try more seasons).")

    # ---------- 3. Episodes vs score ----------
    print("\n===== 3. EPISODES vs SCORE (correlation) =====")
    episodes = df["num_episodes"].to_numpy(dtype=float)
    valid = ~np.isnan(episodes) & ~np.isnan(mean_array) & (episodes != 0)
    if np.sum(valid) >= 2:
        correlation = np.corrcoef(episodes[valid], mean_array[valid])[0, 1]
        print("Correlation:", round(float(correlation), 4))
        summary["episodes_score_correlation"] = round(float(correlation), 4)
    else:
        print("Not enough data.")

    # ---------- 4. Studios with average score above 8 ----------
    print("\n===== 4. STUDIOS WITH AVERAGE SCORE ABOVE 8 =====")
    studio_scores = {}   # studio name -> list of scores
    for studios_text, score in zip(df["studios"], df["mean"]):
        if pd.isna(score) or not studios_text:
            continue
        for studio in studios_text.split(", "):
            if studio not in studio_scores:
                studio_scores[studio] = []
            studio_scores[studio].append(score)

    good_studios = {
        name: (round(float(np.mean(values)), 3), len(values))
        for name, values in studio_scores.items()
        if np.mean(values) > 8 and len(values) >= MIN_TITLES_PER_STUDIO
    }
    if good_studios:
        for name, (average, count) in sorted(good_studios.items(), key=lambda x: x[1][0], reverse=True):
            print(f"{name}: {average} ({count} titles)")
    else:
        print("No studio matches.")
    summary["studios_above_8"] = {name: value[0] for name, value in good_studios.items()}

    # ---------- 5. Score distribution ----------
    print("\n===== 5. SCORE DISTRIBUTION =====")
    counts, edges = np.histogram(scores, bins=10, range=(0, 10))
    biggest = np.max(counts)   # the longest bar will be 40 characters
    for i in range(len(counts)):
        bar_length = int(counts[i] * 40 / biggest)
        print(f"{edges[i]:>4.0f} - {edges[i + 1]:<4.0f} | {'#' * bar_length} {counts[i]}")
    summary["score_histogram"] = [int(c) for c in counts]

    # ---------- 6. Top 10 ----------
    print("\n===== 6. TOP 10 ANIME =====")
    unique_df = df.dropna(subset=["mean"]).drop_duplicates(subset="id")   # each anime once
    top = unique_df.sort_values(["mean", "title"], ascending=[False, True]).head(10)
    print(top[["title", "mean", "season_year"]].to_string(index=False))
    summary["top_10"] = [
        {"title": t, "mean": m} for t, m in zip(top["title"], top["mean"])
    ]

    # fancy indexing: get the 10 best scores with an index array
    unique_scores = unique_df["mean"].to_numpy()
    best_index = np.argsort(unique_scores)[::-1][:10]
    print("\nTop 10 scores (fancy indexing):", unique_scores[best_index])

    # ---------- Save summary ----------
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, "eda_summary.json")
    with open(path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"\nSummary saved to {path}")
