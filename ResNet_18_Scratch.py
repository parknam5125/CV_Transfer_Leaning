import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


SEED = 42
NUM_CLASSES = 10
EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
IMAGE_SIZE = 64

TRAIN_SAMPLES = 6000
VAL_SAMPLES = 2000
TEST_SAMPLES = 2000

DATA_ROOT = "./data"
DEVICE = torch.device("cpu")


def set_seed(seed):
    """Fix random seeds for reproducible subset sampling and training."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_transforms():
    """Use simple CIFAR-10 augmentation for scratch training."""
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    )

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(IMAGE_SIZE, padding=4),
            transforms.ToTensor(),
            normalize,
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return train_transform, eval_transform


def create_subset_indices(dataset_size, sample_count, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(dataset_size, generator=generator)[:sample_count].tolist()


def build_dataloaders():
    """Download CIFAR-10 automatically and create fixed CPU-friendly subsets."""
    train_transform, eval_transform = build_transforms()

    full_train_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=train_transform,
    )
    full_val_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=eval_transform,
    )
    full_test_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=False,
        download=True,
        transform=eval_transform,
    )

    train_val_count = TRAIN_SAMPLES + VAL_SAMPLES
    train_val_indices = create_subset_indices(
        len(full_train_dataset), train_val_count, SEED
    )
    train_indices = train_val_indices[:TRAIN_SAMPLES]
    val_indices = train_val_indices[TRAIN_SAMPLES:]
    test_indices = create_subset_indices(len(full_test_dataset), TEST_SAMPLES, SEED)

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)
    test_dataset = Subset(full_test_dataset, test_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader


def build_scratch_resnet18():
    """Create ResNet-18 without pretrained weights and adapt fc for CIFAR-10."""
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    return model.to(DEVICE)


def train_one_epoch(model, data_loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in data_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate_loss_and_accuracy(model, data_loader, criterion):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_predictions = []
    all_labels = []

    for images, labels in data_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)
        predictions = torch.argmax(outputs, dim=1)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total_samples
    accuracy = accuracy_score(all_labels, all_predictions)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate_test_metrics(model, data_loader):
    model.eval()
    all_predictions = []
    all_labels = []

    for images, labels in data_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )
    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )
    return accuracy, precision, recall


def run_training(train_loader, val_loader, test_loader):
    print("\n" + "=" * 70)
    print("Experiment: ResNet-18 Scratch Training")
    print("=" * 70)

    model = build_scratch_resnet18()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_accuracy = evaluate_loss_and_accuracy(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:.2f}%"
        )

    training_time = time.time() - start_time
    test_accuracy, test_precision, test_recall = evaluate_test_metrics(
        model, test_loader
    )

    result = {
        "history": history,
        "test_accuracy": test_accuracy,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "training_time": training_time,
    }

    print("\nFinal Test Metrics")
    print(f"Accuracy : {test_accuracy * 100:.2f}%")
    print(f"Precision: {test_precision * 100:.2f}%")
    print(f"Recall   : {test_recall * 100:.2f}%")
    print(f"Time     : {training_time / 60:.2f} minutes")

    return result


def plot_curve(values, title, ylabel, file_name, scale=1.0):
    epochs = range(1, EPOCHS + 1)
    values = np.array(values) * scale

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, values, marker="o", label="ResNet-18 Scratch")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(file_name, dpi=200)
    plt.show()
    plt.close()


def save_plots(result):
    print("\n" + "=" * 70)
    print("Saving plots")
    print("=" * 70)

    history = result["history"]
    plot_curve(
        history["train_loss"],
        title="ResNet-18 Scratch Train Loss",
        ylabel="Train Loss",
        file_name="resnet18_scratch_train_loss.png",
    )
    plot_curve(
        history["val_loss"],
        title="ResNet-18 Scratch Validation Loss",
        ylabel="Validation Loss",
        file_name="resnet18_scratch_validation_loss.png",
    )
    plot_curve(
        history["val_accuracy"],
        title="ResNet-18 Scratch Validation Accuracy",
        ylabel="Validation Accuracy (%)",
        file_name="resnet18_scratch_accuracy.png",
        scale=100.0,
    )

    print("Saved: resnet18_scratch_train_loss.png")
    print("Saved: resnet18_scratch_validation_loss.png")
    print("Saved: resnet18_scratch_accuracy.png")


def print_summary(result):
    print("\n" + "=" * 70)
    print("Experiment Summary")
    print("=" * 70)
    print(f"Model     : ResNet-18")
    print(f"Training  : Scratch, weights=None")
    print(f"Accuracy  : {result['test_accuracy'] * 100:.2f}%")
    print(f"Precision : {result['test_precision'] * 100:.2f}%")
    print(f"Recall    : {result['test_recall'] * 100:.2f}%")
    print(f"Time      : {result['training_time'] / 60:.2f} minutes")


def main():
    set_seed(SEED)

    print("Device:", DEVICE)
    print("Dataset: CIFAR-10")
    print(f"Train/Validation/Test samples: {TRAIN_SAMPLES}/{VAL_SAMPLES}/{TEST_SAMPLES}")
    print(f"Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")

    train_loader, val_loader, test_loader = build_dataloaders()
    result = run_training(train_loader, val_loader, test_loader)
    print_summary(result)
    save_plots(result)


if __name__ == "__main__":
    main()
