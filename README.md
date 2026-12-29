# Forecast three years of sticker sales with an LSTM

Kaggle's [Forecasting Sticker Sales](https://www.kaggle.com/competitions/playground-series-s5e1) gives you seven years of daily sales and asks for the next three. This is a small LSTM in PyTorch that got 0.04766 on the private score, so it was 4.8% off on average.

That was a late submission, sent in after the competition had closed, so it isn't ranked. The final leaderboard has 2,722 teams, and 11th place has the same score.

## Run it
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
Join the competition on Kaggle, download the data, and put the three csv files in `data/`. Then:

    python data/get_gdp.py             # GDP per person, from the World Bank
    python -m stickers.submit level    # trains five models, writes out/submission_level.csv
    python -m evals.compare            # does each part help?
    python -m evals.last_month         # the first idea that goes wrong
    python -m evals.cutoffs            # is the level fix real?
    python -m pytest

## What came out
Trained on 2010 to 2013, tested on 2014 to 2016. The network rows are the average of three runs.

| Idea | off by |
|---|---|
| copy the same weekday from the last known year | 14.5% |
| LSTM that reads the last 30 days and guesses three years alone | 33.8% |
| LSTM on the calendar and holidays | 14.5% |
| + GDP, but only what was known in 2013 | 13.1% |
| + GDP of the real year | 4.8% |
| the same, without a memory | 5.4% |
| the same, with a simple RNN | 4.9% |

On Kaggle:

| Submission | private | public |
|---|---|---|
| calendar and holidays | 0.14946 | 0.13163 |
| + GDP, only what was known in 2016 | 0.17484 | 0.11955 |
| + GDP of the real year | 0.07037 | 0.06970 |
| + the level of the last month | 0.04766 | 0.04896 |

## What's where
| File | What it does |
|---|---|
| `stickers/features.py` | Turns a day into 28 numbers |
| `stickers/model.py` | The LSTM, and two simpler networks to compare it with |
| `stickers/train.py` | Trains it, and corrects the level |
| `stickers/submit.py` | Writes the file for Kaggle |
| `evals/` | The tests in the first table |

## Weak points
- It uses the real GDP of the years it guesses. The competition allows outside data, but a shop in 2016 couldn't have known those numbers. Without them it's 13% off.
- The data isn't from a real company. Kaggle made it.
- The level fix helped in three of five tests, and did almost nothing in the other two.

Sales data: Kaggle, CC BY 4.0. It isn't in this repo. GDP: World Bank, CC BY 4.0.
