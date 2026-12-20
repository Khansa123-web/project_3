import torch
import torch.nn as nn


class CarPriceModel(nn.Module):

    def __init__(self, input_size, hidden_size=128, dropout_rate=0.3):
        super(CarPriceModel, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)