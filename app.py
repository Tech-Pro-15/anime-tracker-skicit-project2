"""Streamlit web app for the trained Anime Rating Prediction model.

Run locally with: streamlit run app.py
"""

import json
import os

import streamlit as st

from evaluate import METRICS_PATH
from ml_pipeline import FEATURE_COLUMNS
from predict import predict_rating
from train import MODEL_PATH


st.set_page_config(
    page_title="Anime Rating Predictor",
    page_icon="🎌",
    layout="centered",
)

st.title("🎌 Anime Rating Predictor")
st.write(
    "Enter an anime's characteristics and use the trained machine learning "
    "Pipeline to estimate its MyAnimeList rating."
)

if not os.path.exists(MODEL_PATH):
    st.warning(
        "The trained model has not been created yet. Run `python train.py` "
        "from the project folder, then refresh this page."
    )
    st.stop()

with st.form("anime_prediction_form"):
    st.subheader("Anime information")

    year = st.number_input("Release year", min_value=1900, max_value=2100, value=2026)
    season = st.selectbox("Season", ["winter", "spring", "summer", "fall"])
    episodes = st.number_input(
        "Number of episodes", min_value=0, max_value=1000, value=12
    )
    genre_count = st.number_input(
        "Number of genres", min_value=0, max_value=30, value=2
    )
    studio_count = st.number_input(
        "Number of studios", min_value=0, max_value=30, value=1
    )
    genres = st.text_input("Genres (comma-separated)", "Action, Adventure")
    studios = st.text_input("Studios (comma-separated)", "Unknown")

    submitted = st.form_submit_button("Predict anime rating", type="primary")

if submitted:
    features = {
        "year": year,
        "num_episodes": episodes,
        "genre_count": genre_count,
        "studio_count": studio_count,
        "season": season,
        "genres": genres.strip(),
        "studios": studios.strip(),
    }

    try:
        rating = predict_rating(features)
        st.success(f"Estimated rating: **{rating:.2f} / 10**")
        st.caption(
            "This is a model estimate based on historical data, not an official "
            "MyAnimeList score or a guaranteed future rating."
        )
    except (ValueError, FileNotFoundError, OSError) as error:
        st.error(str(error))

st.divider()
st.subheader("Model evaluation")

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    col1, col2 = st.columns(2)
    col1.metric("MAE", f"{metrics['mae']:.3f}")
    col2.metric("RMSE", f"{metrics['rmse']:.3f}")
    col3, col4 = st.columns(2)
    col3.metric("MSE", f"{metrics['mse']:.3f}")
    col4.metric(
        "R²",
        f"{metrics['r2']:.3f}" if metrics["r2"] is not None else "N/A",
    )
    st.caption(
        f"Calculated on {metrics['test_records']} held-out test records."
    )
else:
    st.info("Run `python evaluate.py` to create the held-out test metrics.")
