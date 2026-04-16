# Movie Recommender System

A content-based movie recommendation system in Python using TMDB metadata.

## Overview

This project reads local TMDB movie metadata and builds recommendations using text similarity over genres, keywords, cast, director, overview, and tagline.

## Setup

1. Clone or copy this folder.
2. Place your TMDB metadata files in a `data/` folder inside this project.
   - `movies_metadata.csv` is required.
   - `credits.csv` is optional but recommended for better cast/director features.
3. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the recommender with a movie title:

```bash
python main.py --metadata data/movies_metadata.csv --credits data/credits.csv --movie "The Dark Knight" --top_n 10
```

If you only have `movies_metadata.csv`, omit `--credits`.

## Web interface

Run the web version locally with Streamlit:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown in the terminal to enter a movie title and get recommendations through your browser.

## How it works

- Loads TMDB metadata from CSV
- Extracts genres, keywords, cast, director, overview, and tagline
- Builds a TF-IDF matrix over combined text features
- Uses cosine similarity to find the most similar movies

## Notes

- Movie titles are matched case-insensitively.
- If an exact title is not found, the script suggests the closest match.
