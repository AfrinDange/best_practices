"""Data loading utilities for the MNIST digit recognition project."""

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(batch_size: int = 64, data_dir: str = "./data"):
    """
    Create and return PyTorch DataLoaders for the MNIST dataset.

    Args:
        batch_size (int): Number of samples per batch.
        data_dir (str): Directory to store or load MNIST data.

    Returns:
        tuple[DataLoader, DataLoader]: Train and test data loaders.
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    train_dataset = datasets.MNIST(
        root=data_dir, train=True, transform=transform, download=True
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, transform=transform, download=True
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    return train_loader, test_loader
