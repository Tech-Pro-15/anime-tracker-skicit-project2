"""Build a simple web page (public/index.html) from the SQLite database.

The charts are made with plain HTML + CSS (colored boxes), tables use pandas.
Run alone with:  python build_site.py
"""
import html
import os
import sqlite3

import numpy as np
import pandas as pd

from config import MIN_TITLES_PER_STUDIO, SEASON_NUMBER, settings
from load import TABLE_NAME

SITE_FOLDER = "public"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MyAnimeList Seasonal ETL + EDA</title>
<style>
  body { font-family: Arial, sans-serif; background: #f4f6fb; color: #222; margin: 0; }
  header { background: #2e51a2; color: white; padding: 24px 20px; }
  header h1 { margin: 0 0 6px 0; }
  main { max-width: 1000px; margin: 0 auto; padding: 20px; }
  section { background: white; border-radius: 8px; padding: 16px 20px; margin-bottom: 20px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.1); }
  h2 { margin-top: 0; color: #2e51a2; font-size: 20px; }
  .cards { display: flex; flex-wrap: wrap; gap: 12px; }
  .card { flex: 1; min-width: 150px; background: #eef2fb; border-radius: 8px; padding: 12px; text-align: center; }
  .card .big { font-size: 26px; font-weight: bold; color: #2e51a2; }
  .row { display: flex; align-items: center; margin: 6px 0; }
  .label { width: 130px; font-size: 14px; }
  .bar-box { flex: 1; background: #e3e8f4; border-radius: 4px; height: 20px; }
  .bar { background: #2e51a2; height: 20px; border-radius: 4px; }
  .value { width: 60px; text-align: right; font-size: 14px; }
  table { border-collapse: collapse; width: 100%; font-size: 14px; }
  th, td { border-bottom: 1px solid #ddd; padding: 6px 8px; text-align: left; }
  th { background: #eef2fb; position: sticky; top: 0; }
  .scroll { max-height: 450px; overflow: auto; }
  footer { text-align: center; color: #666; padding: 20px; font-size: 13px; }
</style>
</head>
<body>
<header>
  <h1>MyAnimeList Seasonal ETL + EDA</h1>
  <div>Data from the MyAnimeList API: seasons @@SEASONS@@</div>
</header>
<main>
  <section>
    <h2>Summary</h2>
    <div class="cards">@@CARDS@@</div>
  </section>
  <section>
    <h2>1. Average score by season</h2>
    @@SEASON_CHART@@
  </section>
  <section>
    <h2>2. Winter vs Summer</h2>
    <div class="cards">@@WINTER_SUMMER@@</div>
  </section>
  <section>
    <h2>3. Episodes vs score</h2>
    <p>Correlation between number of episodes and score: <b>@@CORRELATION@@</b></p>
  </section>
  <section>
    <h2>4. Studios with average score above 8</h2>
    @@STUDIO_TABLE@@
  </section>
  <section>
    <h2>5. Score distribution (number of anime per score range)</h2>
    @@HISTOGRAM@@
    <h3>Score categories</h3>
    @@CATEGORY_CHART@@
  </section>
  <section>
    <h2>6. Top 10 anime</h2>
    @@TOP_TABLE@@
  </section>
  <section>
    <h2>All extracted data</h2>
    <div class="scroll">@@ALL_TABLE@@</div>
  </section>
</main>
<footer>Programming for AI - Project 1 (ETL + EDA Pipeline)</footer>
</body>
</html>
"""


def bar_chart(labels, values, max_value, decimals=2):
    """Make a bar chart from HTML boxes. The longest allowed bar is max_value."""
    rows = []
    for label, value in zip(labels, values):
        width = 0
        if max_value > 0:
            width = float(value) / max_value * 100
        text = f"{float(value):.{decimals}f}"
        rows.append(
            '<div class="row">'
            f'<span class="label">{html.escape(str(label))}</span>'
            f'<div class="bar-box"><div class="bar" style="width:{width:.1f}%"></div></div>'
            f'<span class="value">{text}</span>'
            "</div>"
        )
    return "".join(rows)


def make_card(title, value):
    """One small box with a big number."""
    return f'<div class="card"><div class="big">{value}</div><div>{html.escape(title)}</div></div>'


def build_site(db_path: str) -> None:
    """Read the database and write public/index.html."""
    connection = sqlite3.connect(db_path)
    df = pd.read_sql_query(f"SELECT * FROM {TABLE_NAME}", connection)
    connection.close()

    if df.empty:
        print("No data in the database, website not built.")
        return

    scores = df["mean"].dropna().to_numpy()

    # ----- summary cards -----
    cards = make_card("anime rows", len(df))
    cards += make_card("unique anime", df["id"].nunique())
    cards += make_card("average score", f"{np.mean(scores):.2f}")
    cards += make_card("scores >= 8", int(np.sum(np.greater_equal(scores, 8.0))))

    # ----- 1. average score by season -----
    df["season_number"] = df["season"].map(SEASON_NUMBER)
    by_season = df.groupby(["year", "season_number", "season_year"])["mean"].mean()
    by_season = by_season.reset_index().sort_values(["year", "season_number"])
    season_chart = bar_chart(by_season["season_year"], by_season["mean"], 10)
    seasons_text = ", ".join(by_season["season_year"])

    # ----- 2. winter vs summer -----
    season_array = df["season"].to_numpy()
    mean_array = df["mean"].to_numpy(dtype=float)
    winter = mean_array[(season_array == "winter") & ~np.isnan(mean_array)]
    summer = mean_array[(season_array == "summer") & ~np.isnan(mean_array)]
    if len(winter) > 0 and len(summer) > 0:
        winter_summer = make_card("Winter mean score", f"{np.mean(winter):.3f}")
        winter_summer += make_card("Summer mean score", f"{np.mean(summer):.3f}")
    else:
        winter_summer = "<p>Winter or Summer is not in the data.</p>"

    # ----- 3. correlation -----
    episodes = df["num_episodes"].to_numpy(dtype=float)
    valid = ~np.isnan(episodes) & ~np.isnan(mean_array) & (episodes != 0)
    if np.sum(valid) >= 2:
        correlation = f"{np.corrcoef(episodes[valid], mean_array[valid])[0, 1]:.4f}"
    else:
        correlation = "not enough data"

    # ----- 4. studios above 8 -----
    studio_scores = {}
    for studios_text, score in zip(df["studios"], df["mean"]):
        if pd.isna(score) or not studios_text:
            continue
        for studio in studios_text.split(", "):
            if studio not in studio_scores:
                studio_scores[studio] = []
            studio_scores[studio].append(score)

    studio_rows = []
    for name, values in studio_scores.items():
        if np.mean(values) > 8 and len(values) >= MIN_TITLES_PER_STUDIO:
            studio_rows.append(
                {"studio": name, "average_score": round(float(np.mean(values)), 3), "titles": len(values)}
            )
    if studio_rows:
        studio_df = pd.DataFrame(studio_rows).sort_values("average_score", ascending=False)
        studio_table = studio_df.to_html(index=False)
    else:
        studio_table = "<p>No studio matches.</p>"

    # ----- 5. distribution -----
    counts, edges = np.histogram(scores, bins=10, range=(0, 10))
    hist_labels = [f"{int(edges[i])} - {int(edges[i + 1])}" for i in range(len(counts))]
    histogram = bar_chart(hist_labels, counts, int(np.max(counts)), decimals=0)

    category_order = ["Low", "Average", "Good", "Excellent", "Masterpiece", "Unrated"]
    category_array = df["score_category"].to_numpy()
    category_counts = [int(np.sum(category_array == name)) for name in category_order]
    category_chart = bar_chart(category_order, category_counts, max(category_counts), decimals=0)

    # ----- 6. top 10 (each anime only once) -----
    unique_df = df.dropna(subset=["mean"]).drop_duplicates(subset="id")
    top = unique_df.sort_values(["mean", "title"], ascending=[False, True]).head(10)
    top_table = top[["title", "mean", "season_year"]].to_html(index=False)

    # ----- all data -----
    all_data = df.sort_values("mean", ascending=False)
    all_table = all_data[
        ["title", "season_year", "mean", "num_episodes", "score_category", "genres", "studios"]
    ].to_html(index=False, na_rep="-")

    # ----- put everything into the page -----
    page = PAGE
    page = page.replace("@@SEASONS@@", html.escape(seasons_text))
    page = page.replace("@@CARDS@@", cards)
    page = page.replace("@@SEASON_CHART@@", season_chart)
    page = page.replace("@@WINTER_SUMMER@@", winter_summer)
    page = page.replace("@@CORRELATION@@", correlation)
    page = page.replace("@@STUDIO_TABLE@@", studio_table)
    page = page.replace("@@HISTOGRAM@@", histogram)
    page = page.replace("@@CATEGORY_CHART@@", category_chart)
    page = page.replace("@@TOP_TABLE@@", top_table)
    page = page.replace("@@ALL_TABLE@@", all_table)

    os.makedirs(SITE_FOLDER, exist_ok=True)
    path = os.path.join(SITE_FOLDER, "index.html")
    with open(path, "w", encoding="utf-8") as file:
        file.write(page)
    print(f"Website saved to {path}")


if __name__ == "__main__":
    build_site(settings.db_path)
