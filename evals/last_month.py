"""The first idea everybody tries: read the last 30 days, guess tomorrow, repeat."""
import json

import numpy as np
import torch

from stickers.data import load, mape
from stickers.model import Forecaster

torch.manual_seed(0)
table = load()
sales, days = table.to_numpy().T, table.index
known = int((days.year <= 2013).sum())
good = ~np.isnan(sales).any(axis=1)
sales = sales[good]
middle = np.log(sales[:, :known]).mean(axis=1, keepdims=True)
x = torch.tensor(np.log(sales) - middle, dtype=torch.float32)

model = Forecaster(1)
optimizer = torch.optim.Adam(model.parameters())
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.008, total_steps=2500)
for step in range(2500):
    rows = torch.randint(len(x), (64,))
    piece = torch.randint(known - 31, (64,))[:, None] + torch.arange(31)
    batch = x[rows[:, None], piece]
    guess = model(batch[:, :-1, None])
    loss = (guess - batch[:, 1:])[:, 10:].abs().mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    schedule.step()

with torch.no_grad():
    tomorrow = np.stack([model(x[:, d - 30:d, None])[:, -1].numpy() for d in range(known, len(days))], axis=1)
    rolled = x[:, known - 30:known].clone()
    for _ in range(known, len(days)):
        following = model(rolled[:, -30:, None])[:, -1:]
        rolled = torch.cat([rolled, following], dim=1)
truth = sales[:, known:]
tomorrow, alone = np.exp(tomorrow + middle), np.exp(rolled[:, 30:].numpy() + middle)
print(json.dumps({"tomorrow only": round(mape(truth, tomorrow), 2), "three years alone": round(mape(truth, alone), 2),
                  "first week alone": round(mape(truth[:, :7], alone[:, :7]), 2), "first 90 days alone": round(mape(truth[:, :90], alone[:, :90]), 2)}))
np.savez("out/last_month.npz", truth=truth, tomorrow=tomorrow, alone=alone)
