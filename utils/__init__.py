from collections.abc import Callable
from matplotlib import pyplot
from pathlib import Path
from torch import Tensor
import torch
from torch.nn import Module, CrossEntropyLoss
from torch.optim import Optimizer
from torch.utils.data import DataLoader


class TrainingSummary:
    printing_interval_epochs: int
    epoch_index: int
    training_losses: list[float]
    training_accuracies: list[float]
    validation_losses: list[float]
    validation_accuracies: list[float]

    def __init__(self, printing_interval_epochs: int):
        self.training_losses = []
        self.training_accuracies = []
        self.validation_losses = []
        self.validation_accuracies = []
        self.printing_interval_epochs = printing_interval_epochs
        self.epoch_index = 0

    def append_epoch_summary(
        self,
        training_loss: float,
        training_accuracy: float,
        validation_loss: float,
        validation_accuracy: float,
    ):
        if (self.epoch_index + 1) % self.printing_interval_epochs == 0:
            print(
                f"epoch {self.epoch_index + 1}, training loss {training_loss:.2e}, training accuracy {training_accuracy * 100.0:.2f}%"
                f" validation loss {validation_loss:.2e}, validation accuracy {validation_accuracy * 100.0:.2f}%"
            )

        self.training_losses.append(training_loss)
        self.training_accuracies.append(training_accuracy)
        self.validation_losses.append(validation_loss)
        self.validation_accuracies.append(validation_accuracy)
        self.epoch_index += 1

    def save_plot(self, path: Path):
        figure, ax = pyplot.subplots()
        epoch_numbers = list(range(self.epoch_index))

        ax.plot(epoch_numbers, self.training_losses, label="training loss", color="C0")
        ax.plot(epoch_numbers, self.validation_losses, label="validation loss", color="C1")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(loc="upper right")

        # Only plot accuracy if non-zero (classification)
        if any(a > 0 for a in self.training_accuracies + self.validation_accuracies):
            ax2 = ax.twinx()
            ax2.plot(epoch_numbers, self.training_accuracies, label="training accuracy", color="C0", linestyle="dashed")
            ax2.plot(epoch_numbers, self.validation_accuracies, label="validation accuracy", color="C1", linestyle="dashed")
            ax2.set_ylabel("accuracy")
            ax2.legend(loc="upper left")

        figure.savefig(path, bbox_inches="tight")


def compute_average_epoch_loss(
    model: Module,
    dataloader: DataLoader,
    loss: Callable[[Tensor, Tensor], Tensor],
    optimizer: Optimizer | None = None,
):
    epoch_loss_train = 0.0
    device = next(model.parameters()).device
    for batch in dataloader:
        images, labels = batch
        images, labels = images.to(device), labels.to(device)

        if optimizer is not None:
            optimizer.zero_grad()

        labels_predicted = model(images)
        loss_batch = loss(labels_predicted, labels)

        if optimizer is not None:
            loss_batch.backward()
            optimizer.step()

        epoch_loss_train += loss_batch.item()

    return epoch_loss_train / len(dataloader)


def compute_accuracy(model: Module, dataloader: DataLoader) -> float:
    prediction_count = 0
    correct_prediction_count = 0
    device = next(model.parameters()).device
    for batch in dataloader:
        images, labels = batch
        images, labels = images.to(device), labels.to(device)
        labels_predicted = model(images).argmax(dim=1)
        correct_prediction_count += torch.sum(labels_predicted == labels).item()
        prediction_count += len(images)

    return correct_prediction_count / prediction_count


def fit(
    network: Module,
    optimizer: Optimizer,
    loss: Callable[[Tensor, Tensor], Tensor],
    training_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    epoch_count: int,
) -> TrainingSummary:
    """
    Train a neural network using the provided optimizer and loss function.
    Args:
        network (Module): The neural network to train.
        optimizer (Optimizer): The optimizer to use for training.
        loss (Callable[[Tensor, Tensor], Tensor]): The loss function to use.
        training_dataloader (DataLoader): DataLoader for the training dataset.
        validation_dataloader (DataLoader): DataLoader for the validation dataset.
        epoch_count (int): Number of epochs to train for.
    Returns:
        TrainingSummary: A summary of the training process.
    """
    summary = TrainingSummary(printing_interval_epochs=1)
    is_classification = isinstance(loss, CrossEntropyLoss)

    for _ in range(epoch_count):
        network.train()
        epoch_loss_training = compute_average_epoch_loss(
            network, training_dataloader, loss, optimizer
        )
        epoch_accuracy_training = (
            compute_accuracy(network, training_dataloader) if is_classification else 0.0
        )

        network.eval()
        epoch_loss_validation = compute_average_epoch_loss(
            network, validation_dataloader, loss
        )
        epoch_accuracy_validation = (
            compute_accuracy(network, validation_dataloader) if is_classification else 0.0
        )

        summary.append_epoch_summary(
            epoch_loss_training,
            epoch_accuracy_training,
            epoch_loss_validation,
            epoch_accuracy_validation,
        )

    return summary
