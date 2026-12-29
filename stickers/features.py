"""What the model may know about a day. All of it is on a calendar, years ahead."""
import holidays
import numpy as np

CODES = {"Canada": "CA", "Finland": "FI", "Italy": "IT", "Kenya": "KE", "Norway": "NO", "Singapore": "SG"}


def wave(position):
    """A point on a circle, so the end of the year sits right next to its start."""
    angle = 2 * np.pi * position
    return np.stack([np.sin(angle), np.cos(angle)], axis=1)


def one_hot(value, options):
    return np.array([float(value == option) for option in options])


def calendar(days):
    weekday = np.eye(7)[days.day_of_week]
    year = days.day_of_year.to_numpy() / 366
    two_years = (days.year.to_numpy() % 2 + year) / 2
    return np.concatenate([weekday, wave(year), wave(2 * year), wave(two_years)], axis=1)


def is_holiday(days, country):
    dates = holidays.country_holidays(CODES[country], years=range(2010, 2020))
    return np.array([[float(day in dates)] for day in days])


def build(names, days, with_holidays=True):
    countries, stores, products = [sorted({name[i] for name in names}) for i in range(3)]
    tables = []
    for country, store, product in names:
        who = np.concatenate([one_hot(country, countries), one_hot(store, stores), one_hot(product, products)])
        parts = [calendar(days), np.tile(who, (len(days), 1))]
        if with_holidays:
            parts.append(is_holiday(days, country))
        tables.append(np.concatenate(parts, axis=1))
    return np.array(tables, dtype=np.float32)
