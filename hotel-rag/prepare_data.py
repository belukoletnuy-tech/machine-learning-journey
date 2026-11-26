"""
Step 1: clean the raw Kaggle dataset and turn 515K reviews into one text
"profile" per hotel (~1.5K hotels). These profiles are what the RAG
system searches over.

Dataset: "515K Hotel Reviews Data in Europe" (Kaggle, jiashenliu)
Usage:   python prepare_data.py --input data/Hotel_Reviews.csv
"""
import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd

# The dataset covers exactly 6 cities, one per country, so country -> city works.
COUNTRY_TO_CITY = {
    "United Kingdom": "London",
    "Netherlands": "Amsterdam",
    "France": "Paris",
    "Spain": "Barcelona",
    "Italy": "Milan",
    "Austria": "Vienna",
}

# Placeholders the dataset uses instead of an empty review.
EMPTY_REVIEWS = {"no negative", "no positive", "nothing", "none", "n a", "na", ""}

TRIP_TAGS = ["Leisure trip", "Business trip", "Couple", "Solo traveler",
             "Family with young children", "Family with older children",
             "Group", "Travelers with friends", "With a pet"]


def extract_country(address: str) -> str:
    address = str(address).strip()
    for country in COUNTRY_TO_CITY:
        if address.endswith(country):
            return country
    return "Unknown"


def parse_tags(raw: str) -> list[str]:
    """Tags look like "[' Leisure trip ', ' Couple ', ' Stayed 2 nights ']"."""
    try:
        return [t.strip() for t in ast.literal_eval(raw)]
    except (ValueError, SyntaxError):
        return []


def clean_review(text) -> str:
    text = " ".join(str(text).split())  # collapse whitespace
    return "" if text.lower() in EMPTY_REVIEWS else text


def pick_snippets(texts: pd.Series, n: int, min_words=8, max_words=60) -> list[str]:
    """Keep informative, not-too-long reviews; prefer the most recent ones."""
    out = []
    for t in texts:
        wc = len(t.split())
        if min_words <= wc <= max_words and t not in out:
            out.append(t)
        if len(out) == n:
            break
    return out


def build_profiles(df: pd.DataFrame) -> list[dict]:
    hotels = []
    for name, g in df.groupby("Hotel_Name"):
        g = g.sort_values("Review_Date", ascending=False)
        country = g["country"].iloc[0]
        city = COUNTRY_TO_CITY.get(country, "Unknown")

        tag_counts = Counter(t for tags in g["tags_list"] for t in tags if t in TRIP_TAGS)
        total = len(g)
        audience = [f"{t} ({c * 100 // total}%)" for t, c in tag_counts.most_common(4)]

        liked = pick_snippets(g["pos"], n=8)
        disliked = pick_snippets(g["neg"], n=5)

        avg = round(float(g["Average_Score"].iloc[0]), 1)
        text = (
            f"Hotel: {name}\n"
            f"City: {city}, {country}\n"
            f"Address: {g['Hotel_Address'].iloc[0]}\n"
            f"Average guest score: {avg}/10 based on {total} reviews\n"
            f"Popular with: {', '.join(audience) or 'n/a'}\n"
            f"Guests liked: {' | '.join(liked) or 'n/a'}\n"
            f"Guests complained about: {' | '.join(disliked) or 'n/a'}"
        )
        hotels.append({
            "name": name,
            "city": city,
            "country": country,
            "address": g["Hotel_Address"].iloc[0],
            "avg_score": avg,
            "n_reviews": total,
            "lat": None if pd.isna(g["lat"].iloc[0]) else float(g["lat"].iloc[0]),
            "lng": None if pd.isna(g["lng"].iloc[0]) else float(g["lng"].iloc[0]),
            "text": text,
        })
    return hotels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/Hotel_Reviews.csv")
    ap.add_argument("--output", default="data/hotels.json")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df):,} reviews, {df['Hotel_Name'].nunique():,} hotels")

    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df):,} duplicate rows")

    df["Hotel_Name"] = df["Hotel_Name"].str.strip()
    df["Hotel_Address"] = df["Hotel_Address"].str.strip()
    df["Review_Date"] = pd.to_datetime(df["Review_Date"], format="%m/%d/%Y", errors="coerce")
    df["country"] = df["Hotel_Address"].map(extract_country)
    df["tags_list"] = df["Tags"].map(parse_tags)
    df["pos"] = df["Positive_Review"].map(clean_review)
    df["neg"] = df["Negative_Review"].map(clean_review)

    empty_pos = (df["pos"] == "").mean() * 100
    empty_neg = (df["neg"] == "").mean() * 100
    print(f"Empty/placeholder reviews: positive {empty_pos:.1f}%, negative {empty_neg:.1f}%")

    hotels = build_profiles(df)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(hotels, f, ensure_ascii=False, indent=1)

    by_city = Counter(h["city"] for h in hotels)
    print(f"Saved {len(hotels):,} hotel profiles -> {args.output}")
    print("Hotels per city:", dict(by_city))


if __name__ == "__main__":
    main()
