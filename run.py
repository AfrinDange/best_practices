import argparse
import torch
import wandb
from data import get_dataloaders
from model import CNNModel
from train import Trainer


def main():
    parser = argparse.ArgumentParser(description="MNIST Digit Recognition Trainer")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--project", type=str, default="mnist-pytorch")
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    wandb.init(project=args.project, config=vars(args))
    config = wandb.config

    train_loader, test_loader = get_dataloaders(batch_size=config.batch_size)
    model = CNNModel()
    trainer = Trainer(
        model,
        train_loader,
        test_loader,
        config.device,
        lr=config.lr,
        epochs=config.epochs,
    )
    trainer.train()

    wandb.finish()


if __name__ == "__main__":
    main()
