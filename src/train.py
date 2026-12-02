"""
Train, evaluate and save the YouTube popularity model.

Run from the project root:
    python src/train.py

Needs data/raw/USvideos.csv (see data/README.md).
Writes:
    models/model.joblib                 final random forest (trained on all videos)
    models/metadata.json                keywords, metrics, feature importances
    models/channel_stats.csv            per-channel history used by the app
    models/test_predictions.csv         time-split test predictions (for charts)
    data/processed/videos_clean.csv     one row per video, model features + a few extras
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (  # noqa: E402
    BASE_FEATURES,
    CATEGORY_NAMES,
    MODEL_DIR,
    PROCESSED_CSV,
    RF_PARAMS,
    build_dataset,
)


def score(name, split, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    result = {
        "model": name,
        "split": split,
        "mae": round(float(mean_absolute_error(y_te, pred)), 3),
        "baseline_mae": round(float(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))), 3),
        "r2": round(float(r2_score(y_te, pred)), 3),
    }
    print(f"{name:<32} {split:<7} MAE={result['mae']:.3f}  Baseline={result['baseline_mae']:.3f}  R2={result['r2']:.3f}")
    return model, pred, result


def main():
    print("Building dataset ...")
    df_v, vec, kw_cols, all_features, global_mean = build_dataset()
    print("Unique videos:", len(df_v))

    split = int(len(df_v) * 0.8)
    tr, te = df_v.iloc[:split], df_v.iloc[split:]
    rf = lambda: RandomForestRegressor(**RF_PARAMS)  # noqa: E731
    results = []

    print("\n--- Evaluation ---")
    # 1. Basic features
    _, _, r = score("Basic features", "Time", rf(), tr[BASE_FEATURES], tr["log_views"], te[BASE_FEATURES], te["log_views"])
    results.append(r)
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(df_v[BASE_FEATURES], df_v["log_views"], test_size=0.2, random_state=42)
    _, _, r = score("Basic features", "Random", rf(), Xb_tr, yb_tr, Xb_te, yb_te)
    results.append(r)
    _, _, r = score("Linear regression (basic)", "Random", make_pipeline(StandardScaler(), LinearRegression()), Xb_tr, yb_tr, Xb_te, yb_te)
    results.append(r)

    # 2. Final feature set
    m_time, p_time, r = score("Keywords + channel history", "Time", rf(), tr[all_features], tr["log_views"], te[all_features], te["log_views"])
    results.append(r)
    Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(df_v[all_features], df_v["log_views"], test_size=0.2, random_state=42)
    m_rand, _, r = score("Keywords + channel history", "Random", rf(), Xa_tr, ya_tr, Xa_te, ya_te)
    results.append(r)

    importances = (
        pd.Series(m_rand.feature_importances_, index=all_features).sort_values(ascending=False).round(4)
    )

    # 3. Error for new vs established channels (time split)
    te_check = te[["video_id", "title", "channel_title", "category_id", "publish_time", "views", "log_views", "channel_prev_count"]].copy()
    te_check["pred_log_views"] = p_time
    te_check["abs_err"] = (te_check["pred_log_views"] - te_check["log_views"]).abs()
    te_check["channel_group"] = np.where(te_check["channel_prev_count"] < 5, "New (under 5 earlier videos)", "Established (5+ earlier videos)")
    by_group = te_check.groupby("channel_group")["abs_err"].agg(["mean", "count"]).round(3)
    print("\nError by channel history (time split):")
    print(by_group)

    # 4. Final model on ALL videos (used by the app)
    print("\nTraining final model on all videos ...")
    final = RandomForestRegressor(**RF_PARAMS).fit(df_v[all_features], df_v["log_views"])

    # Channel history for a NEW upload = all of that channel's videos in the dataset
    channel_stats = (
        df_v.groupby("channel_title")
        .agg(mean_log_views=("log_views", "mean"), video_count=("log_views", "size"),
             median_views=("views", "median"), main_category=("category_id", lambda s: int(s.mode().iloc[0])))
        .reset_index()
        .sort_values("video_count", ascending=False)
    )

    MODEL_DIR.mkdir(exist_ok=True)
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_DIR / "model.joblib", compress=3)
    channel_stats.to_csv(MODEL_DIR / "channel_stats.csv", index=False)
    te_check.to_csv(MODEL_DIR / "test_predictions.csv", index=False)

    keep = ["video_id", "title", "channel_title", "publish_time", "trending_date", "views", "likes",
            "dislikes", "comment_count", "comments_disabled", "ratings_disabled", "log_views"] + all_features
    df_v[keep].to_csv(PROCESSED_CSV, index=False)

    metadata = {
        "target": "log1p(views)",
        "features": all_features,
        "base_features": BASE_FEATURES,
        "keywords": list(vec.get_feature_names_out()),
        "global_mean_log_views": global_mean,
        "n_videos": int(len(df_v)),
        "train_period": [str(tr["publish_time"].min().date()), str(tr["publish_time"].max().date())],
        "test_period": [str(te["publish_time"].min().date()), str(te["publish_time"].max().date())],
        "results": results,
        "error_by_channel_group": {k: {"mae": float(v["mean"]), "videos": int(v["count"])} for k, v in by_group.iterrows()},
        "feature_importances": importances.to_dict(),
        "category_names": {str(k): v for k, v in CATEGORY_NAMES.items()},
        "rf_params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Saved model and metadata to", MODEL_DIR)


if __name__ == "__main__":
    main()
