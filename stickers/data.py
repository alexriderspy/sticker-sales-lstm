"""Turn the Kaggle files into one table: one row per day, one column per sticker in a shop."""
import numpy as np
import pandas as pd

KEY = ["country", "store", "product"]


def load(path="data/train.csv"):
    rows = pd.read_csv(path, parse_dates=["date"])
    return rows.pivot_table(index="date", columns=KEY, values="num_sold", dropna=False)


def load_gdp(names, days, last_known=None):
    """How rich the country was that year. With last_known, later years repeat that one."""
    gdp = pd.read_csv("data/gdp.csv").set_index(["country", "year"])["gdp"]
    years = [min(y, last_known or y) for y in days.year]
    return np.array([[gdp[country, y] for y in years] for country, _, _ in names])


def mape(sales, guess):
    """On average, how many percent is the guess off? Days without a sales number don't count."""
    return 100 * np.nanmean(np.abs(guess - sales) / sales)
