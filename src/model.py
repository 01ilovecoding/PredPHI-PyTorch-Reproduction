
import torch
import torch.nn as nn


class PredPHI(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=32,
            kernel_size=3,
            padding="same"
        )

        self.relu = nn.ReLU()

        # Match Keras BatchNormalization defaults
        self.bn1 = nn.BatchNorm2d(
            32,
            eps=1e-3,
            momentum=0.01
        )

        self.pool = nn.MaxPool2d(
            kernel_size=3,
            stride=3
        )

        self.dropout1 = nn.Dropout(0.5)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(512, 1024)

        self.bn2 = nn.BatchNorm1d(
            1024,
            eps=1e-3,
            momentum=0.01
        )

        self.dropout2 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(1024, 2)

        # Keras default Dense/Conv kernel initializer:
        # Glorot Uniform (Xavier Uniform)
        for layer in [self.conv, self.fc1, self.fc2]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):

        x = self.conv(x)
        x = self.relu(x)
        x = self.bn1(x)

        x = self.pool(x)
        x = self.dropout1(x)

        # Convert NCHW -> NHWC before Flatten,
        # matching Keras channels-last flatten ordering.
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu(x)
        x = self.bn2(x)
        x = self.dropout2(x)

        x = self.fc2(x)

        return x
