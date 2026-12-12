"""Losses that ignore missing labels.

A label matrix has one column per target and ``NaN`` wherever a molecule carries no label for
that target. Both losses average over the labelled entries only, so a molecule contributes to
exactly the targets it has, and a column that is entirely missing in a batch contributes
nothing at all rather than a ``NaN`` gradient.
"""

from __future__ import annotations

import torch
from torch.nn import functional as functional_ops


class NoLabelledEntriesError(ValueError):
    """Every entry of the batch was missing, so there is no loss to take."""


def _labelled_mask(labels: torch.Tensor) -> torch.Tensor:
    return ~torch.isnan(labels)


def _mean_over_labelled(
    per_entry_loss: torch.Tensor, mask: torch.Tensor, *, allow_empty: bool
) -> torch.Tensor:
    labelled_count = mask.sum()
    if labelled_count == 0:
        if not allow_empty:
            raise NoLabelledEntriesError(
                "the batch has no labelled entries; check the fold before fitting"
            )
        return per_entry_loss.sum() * 0.0
    return (per_entry_loss * mask).sum() / labelled_count


def masked_mean_squared_error(
    predictions: torch.Tensor, labels: torch.Tensor, *, allow_empty: bool = False
) -> torch.Tensor:
    mask = _labelled_mask(labels)
    safe_labels = torch.nan_to_num(labels, nan=0.0)
    per_entry = functional_ops.mse_loss(predictions, safe_labels, reduction="none")
    return _mean_over_labelled(per_entry, mask, allow_empty=allow_empty)


def masked_binary_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, *, allow_empty: bool = False
) -> torch.Tensor:
    mask = _labelled_mask(labels)
    safe_labels = torch.nan_to_num(labels, nan=0.0)
    per_entry = functional_ops.binary_cross_entropy_with_logits(
        logits, safe_labels, reduction="none"
    )
    return _mean_over_labelled(per_entry, mask, allow_empty=allow_empty)


def masked_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, *, allow_empty: bool = False
) -> torch.Tensor:
    """Multiclass loss over a single label column; ``labels`` holds class indices or ``NaN``."""
    if labels.ndim != 1:
        raise ValueError(f"expected one label column, got shape {tuple(labels.shape)}")
    mask = _labelled_mask(labels)
    if mask.sum() == 0:
        if not allow_empty:
            raise NoLabelledEntriesError(
                "the batch has no labelled entries; check the fold before fitting"
            )
        return logits.sum() * 0.0
    return functional_ops.cross_entropy(logits[mask], labels[mask].long())
