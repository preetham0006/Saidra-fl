import torch.nn as nn


class CropRecommendationNN(nn.Module):

    def __init__(self, input_size=26, num_classes=22):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)