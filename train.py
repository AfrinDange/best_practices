"""Training and evaluation logic for MNIST digit recognition."""

from torch import nn, optim, Tensor
from tqdm import tqdm
import torch
import wandb


class Trainer:
    """Trainer class encapsulating training and evaluation routines."""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        test_loader,
        device: str,
        lr: float = 1e-3,
        epochs: int = 5,
    ):
        """Initialize the trainer with model, data loaders, and training hyperparameters."""
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.lr = lr
        self.epochs = epochs

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def _train_one_epoch(self, epoch: int) -> None:
        """Train the model for a single epoch."""
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training"):
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100 * correct / total
        wandb.log(
            {"Train Loss": avg_loss, "Train Accuracy": accuracy, "Epoch": epoch + 1}
        )
        print(f"Train Loss: {avg_loss:.4f} | Train Accuracy: {accuracy:.2f}%")

    def _evaluate(self, epoch: int) -> float:
        """Evaluate the model on the test set."""
        self.model.eval()
        correct, total, total_loss = 0, 0, 0.0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / len(self.test_loader)
        accuracy = 100 * correct / total
        wandb.log(
            {"Test Loss": avg_loss, "Test Accuracy": accuracy, "Epoch": epoch + 1}
        )
        print(f"Test Loss: {avg_loss:.4f} | Test Accuracy: {accuracy:.2f}%")
        return accuracy

    def train(self) -> None:
        """Train the model for multiple epochs, saving the best checkpoint."""
        best_acc = 0.0
        for epoch in range(self.epochs):
            self._train_one_epoch(epoch)
            acc = self._evaluate(epoch)
            if acc > best_acc:
                best_acc = acc
                torch.save(self.model.state_dict(), "best_model.pth")

        print(f"Training complete. Best Accuracy: {best_acc:.2f}%")
