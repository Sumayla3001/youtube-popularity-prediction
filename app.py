"""
YouTube Popularity Predictor — Streamlit UI

Run:  streamlit run app.py
"""

import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import RF_PARAMS, features_for_new_video  # noqa: E402

MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
PROCESSED_CSV = ROOT / "data" / "processed" / "videos_clean.csv"
NEW_CHANNEL = "➕ New channel (no history)"
IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(page_title="YouTube Popularity Predictor", page_icon="▶️", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_data
def load_metadata():
    with open(MODEL_DIR / "metadata.json") as f:
        return json.load(f)


@st.cache_data
def load_channels():
    return pd.read_csv(MODEL_DIR / "channel_stats.csv")


@st.cache_data
def load_videos():
    return pd.read_csv(PROCESSED_CSV, parse_dates=["publish_time"])


@st.cache_resource
def load_model(features):
    """Load the saved model. If it was saved with an incompatible scikit-learn
    version, retrain it from the processed data (takes a few seconds)."""
    try:
        return joblib.load(MODEL_DIR / "model.joblib"), "saved"
    except Exception:
        videos = load_videos()
        model = RandomForestRegressor(**RF_PARAMS).fit(videos[features], videos["log_views"])
        return model, "retrained"


meta = load_metadata()
channels = load_channels()
model, model_source = load_model(meta["features"])
category_names = {int(k): v for k, v in meta["category_names"].items()}
results = pd.DataFrame(meta["results"])
time_final = results[(results["split"] == "Time") & (results["model"] == "Keywords + channel history")].iloc[0]
group_err = meta["error_by_channel_group"]
MAE_ESTABLISHED = group_err["Established (5+ earlier videos)"]["mae"]
MAE_NEW = group_err["New (under 5 earlier videos)"]["mae"]


def fmt_views(v):
    if v >= 1e9:
        return f"{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:.0f}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("▶️ YouTube Popularity Predictor")
    st.caption("Supervised learning · Random forest regression")
    st.markdown(
        "Predicts how many views a video will get **once it reaches YouTube's trending page**, "
        "using only information known at publishing time."
    )
    st.divider()
    st.metric("Test error (MAE, log scale)", f"{time_final['mae']:.3f}",
              delta=f"{time_final['mae'] - time_final['baseline_mae']:.3f} vs baseline", delta_color="inverse")
    st.metric("Improvement vs baseline", f"{1 - time_final['mae'] / time_final['baseline_mae']:.0%}")
    st.metric("Videos in dataset", f"{meta['n_videos']:,}")
    st.divider()
    st.caption("Data: Kaggle *Trending YouTube Video Statistics* (US, Nov 2017 – Jun 2018).")
    if model_source == "retrained":
        st.info("Saved model was not compatible with your scikit-learn version, so it was retrained on startup.")

tab_predict, tab_eda, tab_perf, tab_about = st.tabs(
    ["🔮 Predict views", "📊 Data exploration", "📈 Model performance", "ℹ️ About"]
)

# ------------------------------------------------------------------ predict
with tab_predict:
    st.header("Predict views for a new video")
    st.caption("Fill in the details of a video before publishing it. Fields marked * are required.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        title = st.text_input("Video title *", placeholder="e.g. Official Music Video ft. Someone (HD)", max_chars=100)
        description = st.text_area("Description", height=130, placeholder="Paste the video description here")
        tags_raw = st.text_input("Tags (comma separated)", placeholder="music, official video, pop")

    with right:
        options = [NEW_CHANNEL] + channels["channel_title"].tolist()
        channel = st.selectbox("Channel", options, index=0,
                               help="Type to search. Pick a channel from the dataset to use its history, "
                                    "or 'New channel' if it is not in the dataset.")
        if channel != NEW_CHANNEL:
            ch_row = channels.loc[channels["channel_title"] == channel].iloc[0]
            default_cat = int(ch_row["main_category"])
        else:
            ch_row = None
            default_cat = 24
        cat_ids = sorted(category_names, key=lambda k: category_names[k])
        category_id = st.selectbox("Category *", cat_ids, index=cat_ids.index(default_cat),
                                   format_func=lambda k: category_names[k])

        c1, c2, c3 = st.columns([1.6, 1.1, 0.8])
        pub_date = c1.date_input("Publish date", value=date.today())
        pub_time = c2.time_input("Publish time", value=time(21, 30), step=timedelta(minutes=30))
        tz_name = c3.radio("Time zone", ["IST", "UTC"], horizontal=False)

    if ch_row is not None:
        st.info(f"**{channel}** — {int(ch_row['video_count'])} trending videos in the dataset, "
                f"median {fmt_views(ch_row['median_views'])} views.")

    predict = st.button("Predict views", type="primary", disabled=not title.strip())

    if predict:
        local = datetime.combine(pub_date, pub_time).replace(tzinfo=IST if tz_name == "IST" else timezone.utc)
        utc = local.astimezone(timezone.utc)  # the model was trained on UTC publish times
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()]

        if ch_row is None:
            prev_mean, prev_count = meta["global_mean_log_views"], 0
        else:
            prev_mean, prev_count = float(ch_row["mean_log_views"]), int(ch_row["video_count"])

        X = features_for_new_video(
            title=title, tags=tags, description=description, category_id=category_id,
            publish_hour=utc.hour, publish_dayofweek=utc.weekday(),
            channel_prev_mean=prev_mean, channel_prev_count=prev_count, keywords=meta["keywords"],
        )[meta["features"]]

        log_pred = float(model.predict(X)[0])
        views = float(np.expm1(log_pred))
        mae = MAE_ESTABLISHED if prev_count >= 5 else MAE_NEW
        low, high = np.expm1(log_pred - mae), np.expm1(log_pred + mae)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted views", fmt_views(views))
        m2.metric("Typical range", f"{fmt_views(low)} – {fmt_views(high)}",
                  help=f"Prediction ± the model's average test error for this kind of channel ({mae:.2f} on the log scale).")
        m3.metric("log(views + 1)", f"{log_pred:.2f}")

        if prev_count >= 5:
            st.success(f"Reliability: **good** — this channel has history (test error for such channels ≈ {MAE_ESTABLISHED:.2f}).")
        else:
            st.warning(f"Reliability: **low** — little or no channel history (test error ≈ {MAE_NEW:.2f}, "
                       "only slightly better than guessing the average).")

        matched = [k for k in meta["keywords"] if X[f"kw_{k}"].iloc[0] > 0]
        with st.expander("What the model saw (input features)"):
            st.write(f"Publish time in UTC: **{utc:%A %d %b %Y, %H:%M}** (hour {utc.hour}, weekday {utc.weekday()})")
            st.write("Title keywords recognised: " + (", ".join(f"`{m}`" for m in matched) if matched else "none"))
            shown = X[[c for c in X.columns if not c.startswith("kw_")]].T.rename(columns={0: "value"})
            st.dataframe(shown, width="stretch")

        st.caption("Note: the model was trained only on videos that reached the trending page, "
                   "so the prediction assumes the video trends.")

# ------------------------------------------------------------------ EDA
with tab_eda:
    st.header("Exploratory data analysis")
    st.caption("Key charts from `notebooks/01_EDA.ipynb`. The notebook has the full analysis and explanations.")

    figs = [
        ("target_distribution", "Views are extremely skewed, so the model predicts log(views + 1)."),
        ("categories", "Music, Gaming and Film get the most views per video; News trends often with low views."),
        ("channels", "The strongest signal: a channel's other videos predict a new video's views (r ≈ 0.70)."),
        ("title_keywords", "Release-style words (teaser, official, ft, trailer) go with higher views."),
        ("publish_time", "Most uploads happen 13:00–20:00 UTC; timing has only a weak effect on views."),
        ("text_vs_views", "Title, tag and description lengths have weak, non-linear relationships with views."),
        ("engagement_vs_views", "Likes and comments track views closely but are excluded: they are not known at publishing time."),
        ("time_trend", "Later videos have higher views, which makes the time-split R² negative."),
    ]
    for name, caption in figs:
        path = FIG_DIR / f"{name}.png"
        if path.exists():
            st.subheader(caption)
            st.image(str(path), width="stretch")

    st.divider()
    st.subheader("Browse the data")
    videos = load_videos()
    videos["category"] = videos["category_id"].map(category_names)
    c1, c2 = st.columns([1, 2])
    cats = c1.multiselect("Category", sorted(videos["category"].dropna().unique()))
    search = c2.text_input("Search title or channel")
    view = videos
    if cats:
        view = view[view["category"].isin(cats)]
    if search:
        s = search.lower()
        view = view[view["title"].str.lower().str.contains(s, regex=False) | view["channel_title"].str.lower().str.contains(s, regex=False)]
    st.caption(f"{len(view):,} videos")
    st.dataframe(
        view[["title", "channel_title", "category", "publish_time", "views", "likes", "comment_count"]]
        .sort_values("views", ascending=False).head(500),
        width="stretch", hide_index=True,
    )

# ------------------------------------------------------------------ performance
with tab_perf:
    st.header("Model performance")
    st.markdown(
        "- **Time split (main test):** train on the oldest 80% of videos, test on the newest 20%.\n"
        "- **Random split:** shuffled 80/20 — an optimistic upper estimate.\n"
        "- **MAE** on the log scale: 1.0 ≈ predictions off by a factor of ~2.7×. **Baseline** = always predict the training average."
    )
    table = results.rename(columns={"model": "Model", "split": "Split", "mae": "MAE",
                                    "baseline_mae": "Baseline MAE", "r2": "R²"})
    table["Improvement"] = (1 - table["MAE"] / table["Baseline MAE"]).map("{:.0%}".format)
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("R² is negative on the time split because the test period's average popularity is higher than the "
               "training period's; MAE vs baseline is the fair comparison there.")

    c1, c2 = st.columns(2)
    for col, name in [(c1, "model_comparison"), (c2, "feature_importance")]:
        if (FIG_DIR / f"{name}.png").exists():
            col.image(str(FIG_DIR / f"{name}.png"), width="stretch")

    st.subheader("Error by channel history (time split)")
    st.dataframe(pd.DataFrame(group_err).T.rename(columns={"mae": "MAE", "videos": "Videos"}), width="stretch")
    if (FIG_DIR / "pred_vs_actual.png").exists():
        st.image(str(FIG_DIR / "pred_vs_actual.png"), width="stretch")

# ------------------------------------------------------------------ about
with tab_about:
    st.header("About this project")
    st.markdown(f"""
**Problem.** Predict the number of views a YouTube video gets, using only information available when it is published.

**Data.** Kaggle *Trending YouTube Video Statistics* (US). 40,949 rows = one row per day a video was on the trending page;
reduced to **{meta['n_videos']:,} unique videos** (highest view count kept).

**Features.**
- Publish hour and weekday (UTC)
- Title length, number of tags, description length, category
- Counts of the 50 most common title words
- Channel history: average log views of the channel's earlier videos, and how many there were

Likes, dislikes and comments are **excluded** because they only exist after publishing (data leakage).

**Model.** Random forest regressor (200 trees, min 20 samples per leaf) on **log(views + 1)**.
Compared with linear regression and a guess-the-average baseline.

**Limitations.** Only trending videos are in the data; no thumbnail / quality / promotion signals;
predictions for new channels are weak.

Full write-up: `reports/Project_Report.pdf`.
""")
