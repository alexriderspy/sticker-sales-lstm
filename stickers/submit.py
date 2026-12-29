"""Train on all seven years and write the file for Kaggle. Run it with: none, known, real or level."""
import sys

import numpy as np
import pandas as pd

from stickers.data import KEY, load, load_gdp
from stickers.features import build
from stickers.train import fix_level, forecast

MODELS = 5

if __name__ == "__main__":
    table = load()
    names, days = list(table.columns), pd.date_range("2010-01-01", "2019-12-31")
    which = sys.argv[1] if len(sys.argv) > 1 else "level"
    features = build(names, days)
    if which == "none":
        gdp = np.ones((len(names), len(days)))
    else:  # "known" stops at 2016, the last year in the training data
        gdp = load_gdp(names, days, last_known=2016 if which == "known" else None)
    sales, guesses = table.to_numpy().T, []
    for seed in range(MODELS):
        guess = forecast(sales, features, gdp, len(table), seed=seed)
        if which == "level":
            guess = fix_level(guess, sales, len(table))
        guesses.append(guess)
        print("model", seed + 1, "of", MODELS, "is done")

    guess = pd.DataFrame(np.mean(guesses, axis=0).T, index=days, columns=table.columns)
    long = guess.rename_axis("date").stack(KEY, future_stack=True).rename("num_sold").reset_index()
    test = pd.read_csv("data/test.csv", parse_dates=["date"])
    answer = test.merge(long, on=["date", *KEY], how="left")
    answer["num_sold"] = answer["num_sold"].round()
    answer[["id", "num_sold"]].to_csv(f"out/submission_{which}.csv", index=False)
    print("saved", len(answer), "rows, missing:", answer["num_sold"].isna().sum())
