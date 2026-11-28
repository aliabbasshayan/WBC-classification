"""Reusable soft-voting and test-time augmentation utilities."""

from typing import Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def tta_batch(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Average probabilities for original, horizontal-flip, and vertical-flip views."""
    views = (
        images,
        torch.flip(images, dims=[3]),
        torch.flip(images, dims=[2]),
    )
    probabilities = []
    with torch.no_grad():
        for view in views:
            probabilities.append(F.softmax(model(view), dim=1))
    return torch.stack(probabilities, dim=0).mean(dim=0)


def soft_vote(
    models: Sequence[nn.Module],
    images: torch.Tensor,
    weights: Iterable[float] | None = None,
    use_tta: bool = False,
) -> torch.Tensor:
    """Return weighted average class probabilities from two or more models."""
    if len(models) < 2:
        raise ValueError("Soft voting requires at least two models.")

    model_weights = list(weights) if weights is not None else [1.0] * len(models)
    if len(model_weights) != len(models) or any(weight <= 0 for weight in model_weights):
        raise ValueError("Each ensemble model must have one positive weight.")

    total_weight = sum(model_weights)
    predictions: List[torch.Tensor] = []
    for model in models:
        if use_tta:
            predictions.append(tta_batch(model, images))
        else:
            predictions.append(F.softmax(model(images), dim=1))

    return sum(weight * prediction for weight, prediction in zip(model_weights, predictions)) / total_weight
