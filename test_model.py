"""Tests for the CNNModel forward pass."""

import torch
from model import CNNModel


def test_model_forward_pass():
    """Test that the CNNModel processes an input batch correctly."""
    model = CNNModel()
    x = torch.randn(8, 1, 28, 28)
    out = model(x)

    # Expect batch size 8, 10 output classes
    assert out.shape == (8, 10)
    assert torch.isfinite(out).all(), "Model output contains NaN or Inf"
