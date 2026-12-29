"""Train the forecaster on pieces of 60 days."""
import numpy as np
import torch

from stickers.model import Forecaster

STEPS = 1800
PIECE = 60   # days in one training example
WARM_UP = 10  # the first days don't count, the memory is still empty


def fit(features, target, memory="lstm", seed=0):
    torch.manual_seed(seed)
    features, target = torch.tensor(features), torch.tensor(target, dtype=torch.float32)
    has_sales = torch.where(~torch.isnan(target).all(dim=1))[0]
    model = Forecaster(features.shape[2], memory)
    optimizer = torch.optim.Adam(model.parameters())
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.008, total_steps=STEPS)

    for step in range(STEPS):
        rows = has_sales[torch.randint(len(has_sales), (64,))]
        starts = torch.randint(target.shape[1] - PIECE, (64,))
        days = starts[:, None] + torch.arange(PIECE)
        guess = model(features[rows[:, None], days])
        truth = target[rows[:, None], days]

        counts = ~torch.isnan(truth)
        counts[:, :WARM_UP] = False
        loss = (guess - truth)[counts].abs().mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return model


def predict(model, features):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(features)).numpy()


def forecast(sales, features, gdp, days_known, memory="lstm", seed=0):
    """Learn from the first days_known days, then guess every day."""
    share = np.log(sales[:, :days_known] / gdp[:, :days_known])
    middle = np.nanmean(share)
    model = fit(features[:, :days_known], share - middle, memory, seed)
    return np.exp(predict(model, features) + middle) * gdp


def fix_level(guess, sales, days_known, recent=30):
    """If the guess was too low in the last known month, lift everything by the same amount."""
    last_month = slice(days_known - recent, days_known)
    return guess * np.nanmedian(sales[:, last_month] / guess[:, last_month])
