"""Does the level fix also help if the training data stops in another year?"""
import sys

import numpy as np

from evals.compare import days, mape, names, real, sales
from stickers.features import build
from stickers.train import fix_level, forecast

for last_year in [int(y) for y in sys.argv[1:]] or [2011, 2012, 2013, 2014, 2015]:
    known = int((days.year <= last_year).sum())
    following = days.year == last_year + 1
    before, after = [], []
    for seed in range(3):
        guess = forecast(sales, build(names, days), real, known, seed=seed)
        before.append(mape(sales[:, following], guess[:, following]))
        after.append(mape(sales[:, following], fix_level(guess, sales, known)[:, following]))
    print(f"guess {last_year + 1}: {np.mean(before):.2f}% off, with the fix {np.mean(after):.2f}%", flush=True)
