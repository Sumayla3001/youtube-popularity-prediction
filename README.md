# ▶️ YouTube Popularity Prediction

A supervised learning (regression) project that predicts **how many views a YouTube video will get**, using only information available **at the time of publishing**. It comes with a **Streamlit web app** for making predictions and exploring the data.

![App screenshot](reports/figures/app_screenshot.png)

---

## 📌 Problem statement

Given a video's title, description, tags, category, publish time and channel, predict its view count.
Engagement numbers (likes, dislikes, comments) are **deliberately not used**. They only exist *after* a video is published, so a model that uses them could not be applied to a new upload (data leakage).

## 📂 Dataset

- **Source:** [Kaggle: Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new) (file `USvideos.csv`)
- **Size:** 40,949 rows. Each row is **one day** a video spent on the US trending page (Nov 2017 – Jun 2018)
- **After cleaning:** **6,351 unique videos** (each video keeps its highest view count)
- The raw CSV (~63 MB) is **not included** in this repo. See [`data/README.md`](data/README.md) for how to download it.
  A small processed file (`data/processed/videos_clean.csv`) is included, so the app runs without the raw data.

## 🔍 Exploratory Data Analysis

The full EDA is in [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb). It has 13 sections, each with charts and an observation. Key findings:

| Finding | How it shaped the model |
|---|---|
| Views are extremely right-skewed (skewness 14.2) | Target = **log(views + 1)** |
| Likes / dislikes / comments correlate 0.79–0.87 with views | **Excluded** (not known at publish time) |
| A channel's other videos strongly predict a new video (r ≈ 0.70) | **Channel history** feature |
| Music, Gaming and Film get the most views; News gets the fewest | Category used as a feature |
| Words like *teaser, official, ft, trailer* go with 2–5× typical views | 50 title-keyword features |
| Text-length features have weak, **non-linear** effects | Random forest beats linear regression |
| Later videos have higher average views | Time-split R² is negative → judge by **MAE vs baseline** |

<p float="left">
  <img src="reports/figures/target_distribution.png" width="49%" />
  <img src="reports/figures/channels.png" width="49%" />
</p>

## 🧠 Features

| Group | Features |
|---|---|
| Publishing time | hour, day of week (UTC) |
| Metadata | title length, number of tags, description length, category |
| Title keywords | counts of the 50 most common title words |
| Channel history | average log views of the channel's **earlier** videos only, and how many there were |

## ⚙️ Method

- **Target:** `log(views + 1)`
- **Model:** `RandomForestRegressor(n_estimators=200, min_samples_leaf=20)`
- **Compared with:** linear regression, and a baseline that always predicts the training average
- **Evaluation:**
  - **Time split (main):** train on the oldest 80% of videos, test on the newest 20%. This matches real use.
  - **Random split (upper estimate):** shuffled 80/20; inflated because the same channel can appear in both sets
- **Metric:** Mean Absolute Error (MAE) on the log scale. An MAE of 1.0 means predictions are off by a factor of about 2.7×.

## 📈 Results

| Model | Split | MAE | Baseline MAE | R² |
|---|---|---|---|---|
| Basic features | Time | 1.495 | 1.665 | -1.29 |
| Basic features | Random | 1.356 | 1.485 | 0.18 |
| Linear regression (basic features) | Random | 1.439 | 1.485 | 0.07 |
| **Keywords + channel history** | **Time** | **1.098** | **1.665** | -0.50 |
| Keywords + channel history | Random | 1.193 | 1.485 | 0.33 |

- On the time split, the final model has **34% lower error** than the baseline.
- **Channel history** is the most important feature (~63% of importance).
- **Established channels** (5+ earlier videos): MAE **0.84**. **New channels**: MAE **1.44**, only slightly better than guessing.

<p float="left">
  <img src="reports/figures/feature_importance.png" width="49%" />
  <img src="reports/figures/pred_vs_actual.png" width="49%" />
</p>

## 🖥️ Streamlit app

The app (`app.py`) has four tabs:

1. **Predict views.** Enter a title, description, tags, category, channel and publish time (IST or UTC). You get the predicted views, a typical range and a reliability note.
2. **Data exploration.** Key EDA charts, plus a searchable table of all videos.
3. **Model performance.** Results table, model comparison, feature importance and error by channel type.
4. **About.** A short project summary.

## 🗂️ Project structure

```
youtube-popularity-prediction/
├── app.py                       # Streamlit UI
├── requirements.txt
├── README.md
├── src/
│   ├── pipeline.py              # data loading + feature engineering (shared by everything)
│   └── train.py                 # evaluates, trains and saves the final model
├── notebooks/
│   ├── 01_EDA.ipynb             # detailed exploratory data analysis
│   ├── 02_Modeling.ipynb        # modelling and evaluation
│   └── archive/
│       └── original_experiments.ipynb   # first experiments
├── models/
│   ├── model.joblib             # trained random forest
│   ├── metadata.json            # features, keywords, metrics
│   ├── channel_stats.csv        # channel history used by the app
│   └── test_predictions.csv     # time-split test predictions
├── data/
│   ├── README.md                # how to get the raw data
│   ├── raw/                     # put USvideos.csv here (not committed)
│   └── processed/videos_clean.csv
└── reports/
    ├── Project_Report.pdf
    └── figures/                 # charts used in the README and app
```

## 🚀 How to run

```bash
# 1. Clone
git clone https://github.com/<your-username>/youtube-popularity-prediction.git
cd youtube-popularity-prediction

# 2. Create a virtual environment and install packages
python -m venv venv
# Windows:  venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

# 3. Run the app (works straight away with the included model)
streamlit run app.py
```

The app opens at http://localhost:8501.

**To retrain the model or run the notebooks**, first download `USvideos.csv` into `data/raw/` (see [`data/README.md`](data/README.md)), then:

```bash
python src/train.py          # prints the results table and rewrites models/
jupyter notebook notebooks/  # open 01_EDA.ipynb or 02_Modeling.ipynb
```

> If your scikit-learn version cannot load `models/model.joblib`, the app retrains the model automatically from `data/processed/videos_clean.csv` (this takes a few seconds).

## 🌐 Share the app with a public link (Cloudflare Tunnel)

You can share the app running on your own laptop without deploying it anywhere:

1. Install `cloudflared`: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
   - Windows: `winget install --id Cloudflare.cloudflared`
   - Mac: `brew install cloudflared`
2. Start the app: `streamlit run app.py`
3. In a **second** terminal, run:
   ```bash
   cloudflared tunnel --url http://localhost:8501
   ```
4. Copy the `https://<random-name>.trycloudflare.com` link it prints. Anyone with that link can use the app while both terminals stay open.

## ⚠️ Limitations

- **Biased sample:** only videos that reached the trending page are included. The model learns what *trending* videos look like.
- **Missing signals:** thumbnails, video quality, promotion and subscriber count are not available.
- **Minor leak:** the title-keyword vectorizer is fit on all titles. It learns vocabulary only, not popularity, so the effect is small.
- **Weak on new channels:** predictions depend heavily on channel history.
- **Random-split score is inflated** because the same channel can appear in both training and test sets.

## 🛠️ Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · Jupyter

## 📄 Report

The full project report is in [`reports/Project_Report.pdf`](reports/Project_Report.pdf).
