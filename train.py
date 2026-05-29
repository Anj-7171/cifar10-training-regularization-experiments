import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import matplotlib.pyplot as plt
import pandas as pd

from model import SimpleCNN
from utils import train_one_epoch, evaluate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
EPOCHS = 15
LR = 0.001

# ---------------------------------------------------
# CONDITIONS
# ---------------------------------------------------

conditions = {
    "Baseline": {
        "bn": False,
        "dropout": 0.0,
        "augmentation": False
    },

    "BatchNorm": {
        "bn": True,
        "dropout": 0.0,
        "augmentation": False
    },

    "BN + Dropout": {
        "bn": True,
        "dropout": 0.3,
        "augmentation": False
    },

    "BN + Dropout + Aug": {
        "bn": True,
        "dropout": 0.3,
        "augmentation": True
    }
}

all_results = {}

# ---------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------

for name, config in conditions.items():

    print(f"\nTraining: {name}")

    # Augmentation
    if config["augmentation"]:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2
            ),
            transforms.ToTensor()
        ])
    else:
        train_transform = transforms.ToTensor()

    test_transform = transforms.ToTensor()

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=test_transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = SimpleCNN(
        use_bn=config["bn"],
        dropout_rate=config["dropout"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=LR)

    train_losses = []
    val_losses = []

    train_accs = []
    val_accs = []

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_acc = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Acc: {train_acc:.2f}% "
            f"Val Acc: {val_acc:.2f}%"
        )

    all_results[name] = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "final_train_acc": train_accs[-1],
        "final_val_acc": val_accs[-1],
        "gap": train_accs[-1] - val_accs[-1]
    }

# ---------------------------------------------------
# PLOT LOSS CURVES
# ---------------------------------------------------

plt.figure(figsize=(12, 8))

for name, result in all_results.items():
    plt.plot(result["train_losses"], label=f"{name} Train")
    plt.plot(result["val_losses"], linestyle='--', label=f"{name} Val")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("results_loss_plot.png")
plt.savefig("results/plots/results_loss_plot.png")
plt.show()

# ---------------------------------------------------
# RESULTS TABLE
# ---------------------------------------------------

table = []

for name, result in all_results.items():
    table.append({
        "Condition": name,
        "Train Accuracy": round(result["final_train_acc"], 2),
        "Validation Accuracy": round(result["final_val_acc"], 2),
        "Overfitting Gap": round(result["gap"], 2)
    })

df = pd.DataFrame(table)

print("\nFinal Results")
print(df)

df.to_csv("results/tables/results_table.csv", index=False)