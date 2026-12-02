"""
Shared data-preparation code for the YouTube popularity prediction project.

The same functions are used by:
  - src/train.py          (trains and saves the model)
  - notebooks/*.ipynb     (EDA and modelling)
  - app.py                (Streamlit UI, to build features for a new video)

Target: log(views + 1), where "views" is the highest view count a video
reached while it was on YouTube's trending page.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "USvideos.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "videos_clean.csv"
MODEL_DIR = ROOT / "models"

# YouTube US category ids -> names (from US_category_id.json in the Kaggle dataset)
CATEGORY_NAMES = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
    43: "Shows",
}

BASE_FEATURES = [
    "publish_hour",
    "publish_dayofweek",
    "title_length",
    "tag_count",
    "description_length",
    "category_id",
]
CHANNEL_FEATURES = ["channel_prev_mean", "channel_prev_count"]
N_KEYWORDS = 50

RF_PARAMS = dict(n_estimators=200, min_samples_leaf=20, random_state=42, n_jobs=-1)


# ---------------------------------------------------------------- loading
def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw Kaggle CSV.

    The csv module is used instead of pd.read_csv because, on this file,
    pandas with on_bad_lines="skip" silently dropped most rows (descriptions
    contain newlines). The csv module keeps all 40,949 rows.
    """
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if len(r) == len(header)]
    df = pd.DataFrame(rows, columns=header)

    for col in ["views", "likes", "dislikes", "comment_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["category_id"] = pd.to_numeric(df["category_id"], errors="coerce")
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True)
    df["trending_date"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
    for col in ["comments_disabled", "ratings_disabled", "video_error_or_removed"]:
        df[col] = df[col].str.strip().str.lower() == "true"
    df = df.dropna(subset=["views"])
    df["log_views"] = np.log1p(df["views"])
    return df


# ---------------------------------------------------------------- features
def count_tags(tags: pd.Series) -> pd.Series:
    """Number of tags. Tags are separated by '|'. '[none]' counts as 1 (same as the original code)."""
    return tags.fillna("").str.count(r"\|") + 1


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that are known at publishing time."""
    df = df.copy()
    df["publish_hour"] = df["publish_time"].dt.hour
    df["publish_dayofweek"] = df["publish_time"].dt.dayofweek
    df["title_length"] = df["title"].str.len()
    df["tag_count"] = count_tags(df["tags"])
    df["description_length"] = df["description"].fillna("").str.len()
    return df.dropna(subset=BASE_FEATURES + ["log_views"])


def one_row_per_video(df: pd.DataFrame) -> pd.DataFrame:
    """A video appears once per day it trended. Keep its highest view count, sort by publish time."""
    return (
        df.sort_values("views", ascending=False)
        .drop_duplicates("video_id")
        .sort_values("publish_time")
        .copy()
    )


def fit_vectorizer(titles: pd.Series) -> CountVectorizer:
    vec = CountVectorizer(max_features=N_KEYWORDS, stop_words="english")
    vec.fit(titles.fillna(""))
    return vec


def keyword_frame(vec: CountVectorizer, titles: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        vec.transform(titles.fillna("")).toarray(),
        columns=["kw_" + w for w in vec.get_feature_names_out()],
        index=titles.index,
    )


def add_channel_history(df_v: pd.DataFrame, global_mean: float) -> pd.DataFrame:
    """Average log views of the channel's EARLIER videos only (no future information).

    df_v must already be sorted by publish_time. A channel's first video gets
    the training-period global mean.
    """
    df_v = df_v.copy()
    df_v["channel_prev_mean"] = df_v.groupby("channel_title")["log_views"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df_v["channel_prev_count"] = df_v.groupby("channel_title").cumcount()
    df_v["channel_prev_mean"] = df_v["channel_prev_mean"].fillna(global_mean)
    return df_v


def build_dataset(path=RAW_CSV):
    """Full pipeline from raw CSV to the modelling table (same steps as the project report).

    Returns (df_v, vectorizer, keyword_columns, all_feature_columns, global_mean).
    """
    df = add_basic_features(load_raw(path))
    df_v = one_row_per_video(df)

    vec = fit_vectorizer(df_v["title"])  # note: fit on all titles (vocabulary only; stated in report)
    kw = keyword_frame(vec, df_v["title"])
    df_v = pd.concat([df_v, kw], axis=1)
    kw_cols = list(kw.columns)

    split = int(len(df_v) * 0.8)
    global_mean = float(df_v["log_views"].iloc[:split].mean())  # training period only
    df_v = add_channel_history(df_v, global_mean)

    all_features = BASE_FEATURES + kw_cols + CHANNEL_FEATURES
    return df_v, vec, kw_cols, all_features, global_mean


# ---------------------------------------------------------------- single new video (used by the app)
def features_for_new_video(
    *,
    title: str,
    tags: list,
    description: str,
    category_id: int,
    publish_hour: int,
    publish_dayofweek: int,
    channel_prev_mean: float,
    channel_prev_count: int,
    keywords: list,
) -> pd.DataFrame:
    """Build the one-row feature table the model expects for a video that is about to be published."""
    vec = CountVectorizer(vocabulary=keywords, stop_words="english")
    kw_counts = vec.transform([title or ""]).toarray()[0]

    row = {
        "publish_hour": publish_hour,
        "publish_dayofweek": publish_dayofweek,
        "title_length": len(title or ""),
        # training data stores "[none]" for no tags, which counts as 1
        "tag_count": max(len(tags), 1),
        "description_length": len(description or ""),
        "category_id": category_id,
    }
    for word, count in zip(keywords, kw_counts):
        row["kw_" + word] = int(count)
    row["channel_prev_mean"] = channel_prev_mean
    row["channel_prev_count"] = channel_prev_count
    return pd.DataFrame([row])
