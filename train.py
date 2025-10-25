import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import wandb


class Trainer:
    def __init__(self, model, train_loader, test_loader, device, lr=1e-3, epochs=5):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.lr = lr
        self.epochs = epochs

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def train_one_epoch(self, epoch):
        self.model.train()
        total_loss, correct, total = 0, 0, 0
        for images, labels in tqdm(self.train_loader, desc=f"Epoch {epoch+1} Training"):
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        avg_loss = total_loss / len(self.train_loader)
        wandb.log({"Train Loss": avg_loss, "Train Accuracy": acc, "Epoch": epoch + 1})
        print(f"Train Loss: {avg_loss:.4f}, Train Accuracy: {acc:.2f}%")

    def evaluate(self, epoch):
        self.model.eval()
        correct, total, test_loss = 0, 0, 0
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                test_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        avg_loss = test_loss / len(self.test_loader)
        wandb.log({"Test Loss": avg_loss, "Test Accuracy": acc, "Epoch": epoch + 1})
        print(f"Test Loss: {avg_loss:.4f}, Test Accuracy: {acc:.2f}%")
        return acc

    def train(self):
        best_acc = 0
        for epoch in range(self.epochs):
            self.train_one_epoch(epoch)
            acc = self.evaluate(epoch)
            if acc > best_acc:
                best_acc = acc
                torch.save(self.model.state_dict(), "best_model.pth")
        print(f"Training complete. Best Accuracy: {best_acc:.2f}%")
