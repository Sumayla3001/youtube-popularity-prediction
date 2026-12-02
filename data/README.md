# Data

## Raw data (not in the repo)

`USvideos.csv` is about 63 MB, so it is not committed to GitHub.

1. Download it from Kaggle: https://www.kaggle.com/datasets/datasnaek/youtube-new
2. Unzip and copy **`USvideos.csv`** into this folder:

```
data/raw/USvideos.csv
```

You only need the raw file to run `src/train.py` or the notebooks. The Streamlit app works without it.

## Processed data (in the repo)

`processed/videos_clean.csv` has one row per video (6,351 videos) with the model features. It is created by `python src/train.py`.
