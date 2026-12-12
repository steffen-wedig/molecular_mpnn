from __future__ import annotations

import math

import pytest
import torch

from molecular_mpnn.losses import (
    NoLabelledEntriesError,
    masked_binary_cross_entropy,
    masked_cross_entropy,
    masked_mean_squared_error,
)

NAN = float("nan")


def test_missing_labels_do_not_change_the_regression_loss():
    predictions = torch.tensor([[1.0, 5.0], [2.0, 9.0]])
    complete = torch.tensor([[1.5, 5.0], [2.5, 9.0]])
    with_gaps = torch.tensor([[1.5, NAN], [2.5, NAN]])

    # The second column is exact in one and missing in the other, so the means differ by the
    # count alone: 0.25 over four entries against 0.25 over two.
    assert masked_mean_squared_error(predictions, complete).item() == pytest.approx(
        0.125
    )
    assert masked_mean_squared_error(predictions, with_gaps).item() == pytest.approx(
        0.25
    )


def test_a_missing_label_contributes_no_gradient():
    predictions = torch.zeros(2, 2, requires_grad=True)
    labels = torch.tensor([[1.0, NAN], [NAN, NAN]])
    masked_mean_squared_error(predictions, labels).backward()
    assert predictions.grad is not None
    assert predictions.grad[0, 0] != 0.0
    assert predictions.grad[0, 1].item() == 0.0
    assert predictions.grad[1].abs().sum().item() == 0.0


def test_an_all_missing_column_gives_no_nan_gradient():
    predictions = torch.zeros(3, 2, requires_grad=True)
    labels = torch.tensor([[1.0, NAN], [0.0, NAN], [1.0, NAN]])
    loss = masked_binary_cross_entropy(predictions, labels)
    loss.backward()
    assert math.isfinite(loss.item())
    assert torch.isfinite(predictions.grad).all()
    assert predictions.grad[:, 1].abs().sum().item() == 0.0


def test_an_all_missing_batch_raises_by_default():
    predictions = torch.zeros(2, 2, requires_grad=True)
    labels = torch.full((2, 2), NAN)
    with pytest.raises(NoLabelledEntriesError):
        masked_mean_squared_error(predictions, labels)
    with pytest.raises(NoLabelledEntriesError):
        masked_binary_cross_entropy(predictions, labels)


def test_an_all_missing_batch_can_be_allowed_and_then_gives_zero():
    predictions = torch.zeros(2, 2, requires_grad=True)
    labels = torch.full((2, 2), NAN)
    loss = masked_mean_squared_error(predictions, labels, allow_empty=True)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.isfinite(predictions.grad).all()


def test_binary_loss_matches_the_unmasked_one_when_nothing_is_missing():
    logits = torch.tensor([[0.5, -1.0], [2.0, 0.0]])
    labels = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    assert masked_binary_cross_entropy(logits, labels).item() == pytest.approx(
        expected.item()
    )


def test_multiclass_loss_skips_missing_rows():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    labels = torch.tensor([0.0, 1.0, NAN])
    expected = torch.nn.functional.cross_entropy(logits[:2], torch.tensor([0, 1]))
    assert masked_cross_entropy(logits, labels).item() == pytest.approx(expected.item())


def test_multiclass_loss_needs_one_label_column():
    with pytest.raises(ValueError, match="one label column"):
        masked_cross_entropy(torch.zeros(2, 3), torch.zeros(2, 2))
