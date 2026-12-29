"""Hide the last three years, guess them, and see how far off each idea is."""
import json
import sys

import numpy as np
import pandas as pd

from stickers.data import load, load_gdp, mape
from stickers.features import build
from stickers.train import fix_level, forecast

table = load()
sales, names, days = table.to_numpy().T, list(table.columns), table.index
known = int((days.year <= 2013).sum())
flat = np.ones_like(sales)


def last_year():
    """The same weekday in 2013, a whole number of weeks back."""
    back = [day - pd.Timedelta(days=364 * (day.year - 2013)) for day in days[known:]]
    return np.concatenate([sales[:, :known], table.loc[back].to_numpy().T], axis=1)


def run(memory="lstm", with_holidays=True, gdp=None):
    features = build(names, days, with_holidays)
    return [forecast(sales, features, gdp, known, memory, seed) for seed in range(3)]


def run_fixed():
    return [fix_level(guess, sales, known) for guess in run(gdp=real)]


real, frozen = load_gdp(names, days), load_gdp(names, days, last_known=2013)
IDEAS = {
    "same weekday, last known year": lambda: [last_year()],
    "LSTM, calendar and holidays": lambda: run(gdp=flat),
    "+ GDP, but only what we knew in 2013": lambda: run(gdp=frozen),
    "+ GDP of the real year": lambda: run(gdp=real),
    "+ the level of the last month": run_fixed,
    "the same, no memory": lambda: run("none", gdp=real),
    "the same, simple RNN": lambda: run("rnn", gdp=real),
    "the same, LSTM without holidays": lambda: run(with_holidays=False, gdp=real),
}

if __name__ == "__main__":
    wanted = sys.argv[1:] or IDEAS
    for name in wanted:
        guesses = IDEAS[name]()
        scores = [round(float(mape(sales[:, known:], g[:, known:])), 2) for g in guesses]
        years = [round(float(np.mean([mape(sales[:, days.year == y], g[:, days.year == y]) for g in guesses])), 2) for y in (2014, 2015, 2016)]
        print(json.dumps({"idea": name, "off by %": round(np.mean(scores), 2), "runs": scores, "by year": years}), flush=True)
