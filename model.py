import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, use_bn=False, dropout_rate=0.0):
        super(SimpleCNN, self).__init__()

        layers = []

        # Block 1
        layers.append(nn.Conv2d(3, 32, kernel_size=3, padding=1))

        if use_bn:
            layers.append(nn.BatchNorm2d(32))

        layers.append(nn.ReLU())
        layers.append(nn.MaxPool2d(2))

        # Block 2
        layers.append(nn.Conv2d(32, 64, kernel_size=3, padding=1))

        if use_bn:
            layers.append(nn.BatchNorm2d(64))

        layers.append(nn.ReLU())
        layers.append(nn.MaxPool2d(2))

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x