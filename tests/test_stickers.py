import numpy as np
import pandas as pd
import torch

from stickers.data import mape
from stickers.features import is_holiday, wave
from stickers.model import Forecaster
from stickers.train import fix_level


def test_mape_skips_missing_days():
    assert mape(np.array([[100, np.nan]]), np.array([[90, 5]])) == 10


def test_december_sits_next_to_january():
    points = wave(np.array([1 / 366, 365 / 366, 0.5]))
    assert np.linalg.norm(points[0] - points[1]) < 0.05 < np.linalg.norm(points[0] - points[2])


def test_each_country_has_its_own_holidays():
    day = pd.DatetimeIndex(["2017-12-06"])  # Independence Day in Finland
    assert is_holiday(day, "Finland")[0, 0] == 1 and is_holiday(day, "Norway")[0, 0] == 0


def test_lstm_never_sees_later_days():
    torch.manual_seed(0)
    model, days = Forecaster(3), torch.rand(1, 20, 3)
    before = model(days)[0, :10]
    days[0, 10:] = 0
    assert torch.allclose(before, model(days)[0, :10])


def test_level_fix_only_uses_known_days():
    guess, sales = np.full((1, 100), 100.0), np.full((1, 100), 110.0)
    sales[0, 60:] = 999  # the future
    assert np.allclose(fix_level(guess, sales, 60), 110)
