"""A small network that reads the days in order and guesses the sales of each one."""
from torch import nn


class Forecaster(nn.Module):
    def __init__(self, inputs, memory="lstm", size=64):
        super().__init__()
        self.memory = memory
        if memory == "lstm":
            self.read = nn.LSTM(inputs, size, batch_first=True)
        elif memory == "rnn":
            self.read = nn.RNN(inputs, size, batch_first=True)
        else:  # no memory: every day is looked at alone
            self.read = nn.Sequential(nn.Linear(inputs, size), nn.ReLU(), nn.Linear(size, size), nn.ReLU())
        self.guess = nn.Linear(size, 1)

    def forward(self, days):
        notes = self.read(days)
        if self.memory != "none":
            notes, _ = notes
        return self.guess(notes).squeeze(-1)
