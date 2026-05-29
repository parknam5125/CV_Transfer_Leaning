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
IMAGE_SIZE = 64

TRAIN_SAMPLES = 6000
VAL_SAMPLES = 2000
TEST_SAMPLES = 2000

DATA_ROOT = "./data"
DEVICE = torch.device("cpu")


EXPERIMENTS = [
    {
        "name": "Head-only fine-tuning",
        "short_name": "Head-only",
        "strategy": "head_only",
        "learning_rate": 1e-3,
    },
    {
        "name": "Partial fine-tuning",
        "short_name": "Partial",
        "strategy": "partial",
        "learning_rate": 1e-4,
    },
    {
        "name": "Full fine-tuning",
        "short_name": "Full",
        "strategy": "full",
        "learning_rate": 1e-5,
    },
]


def set_seed(seed):
    """Fix random seeds for reproducible subset sampling and training."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_transforms():
    """Use ImageNet-style preprocessing because ResNet-50 was pretrained on ImageNet."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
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


def load_pretrained_resnet50():
    """Load ImageNet-pretrained ResNet-50 and replace the classifier for CIFAR-10."""
    try:
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
    except AttributeError:
        model = models.resnet50(pretrained=True)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    return model.to(DEVICE)


def configure_trainable_layers(model, strategy):
    """Select which parts of ResNet-50 should be updated in each experiment."""
    if strategy == "head_only":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    elif strategy == "partial":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    elif strategy == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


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


def run_experiment(experiment, train_loader, val_loader, test_loader):
    print("\n" + "=" * 70)
    print(f"Experiment: {experiment['name']}")
    print("=" * 70)

    model = load_pretrained_resnet50()
    configure_trainable_layers(model, experiment["strategy"])

    trainable_params = count_trainable_parameters(model)
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Learning rate: {experiment['learning_rate']}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=experiment["learning_rate"],
    )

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
        "name": experiment["name"],
        "short_name": experiment["short_name"],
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


def plot_metric(results, metric_key, title, ylabel, file_name, scale=1.0):
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(8, 5))
    for result in results:
        values = np.array(result["history"][metric_key]) * scale
        plt.plot(
            epochs,
            values,
            marker="o",
            label=result["short_name"],
        )

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(file_name, dpi=200)
    plt.show()
    plt.close()


def save_comparison_plots(results):
    print("\n" + "=" * 70)
    print("Saving comparison plots")
    print("=" * 70)

    plot_metric(
        results,
        metric_key="train_loss",
        title="Train Loss Comparison",
        ylabel="Train Loss",
        file_name="resnet50_train_loss_comparison.png",
    )
    plot_metric(
        results,
        metric_key="val_loss",
        title="Validation Loss Comparison",
        ylabel="Validation Loss",
        file_name="resnet50_validation_loss_comparison.png",
    )
    plot_metric(
        results,
        metric_key="val_accuracy",
        title="Validation Accuracy Comparison",
        ylabel="Validation Accuracy (%)",
        file_name="resnet50_accuracy_comparison.png",
        scale=100.0,
    )

    print("Saved: resnet50_train_loss_comparison.png")
    print("Saved: resnet50_validation_loss_comparison.png")
    print("Saved: resnet50_accuracy_comparison.png")


def print_summary_table(results):
    print("\n" + "=" * 70)
    print("Experiment Summary")
    print("=" * 70)
    print(
        f"{'Strategy':<28}"
        f"{'Accuracy':>12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'Time(min)':>12}"
    )
    print("-" * 76)

    for result in results:
        print(
            f"{result['short_name']:<28}"
            f"{result['test_accuracy'] * 100:>11.2f}%"
            f"{result['test_precision'] * 100:>11.2f}%"
            f"{result['test_recall'] * 100:>11.2f}%"
            f"{result['training_time'] / 60:>12.2f}"
        )


def main():
    set_seed(SEED)

    print("Device:", DEVICE)
    print("Dataset: CIFAR-10")
    print(f"Train/Validation/Test samples: {TRAIN_SAMPLES}/{VAL_SAMPLES}/{TEST_SAMPLES}")
    print(f"Epochs: {EPOCHS}, Batch size: {BATCH_SIZE}")

    train_loader, val_loader, test_loader = build_dataloaders()

    results = []
    for experiment in EXPERIMENTS:
        result = run_experiment(experiment, train_loader, val_loader, test_loader)
        results.append(result)

    print_summary_table(results)
    save_comparison_plots(results)


if __name__ == "__main__":
    main()
