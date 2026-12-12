from __future__ import annotations

import pytest
import torch

from molecular_mpnn.featurization import (
    batch_molecular_graphs,
    molecular_graph_from_smiles,
)
from molecular_mpnn.model import (
    DirectedMessagePassingConfig,
    DirectedMessagePassingNetwork,
)

SMILES = ["CCO", "c1ccccc1", "C", "CC(=O)Oc1ccccc1C(=O)O", "C[C@@H](N)C(=O)O"]


def build_batch(smiles: list[str]):
    return batch_molecular_graphs([molecular_graph_from_smiles(s) for s in smiles])


def build_network(output_size: int = 1, **overrides) -> DirectedMessagePassingNetwork:
    torch.manual_seed(0)
    config = DirectedMessagePassingConfig(hidden_size=32, **overrides)
    return DirectedMessagePassingNetwork(config, output_size=output_size)


def test_output_shape_is_one_row_per_molecule():
    network = build_network(output_size=3)
    predictions = network(build_batch(SMILES))
    assert predictions.shape == (len(SMILES), 3)
    assert torch.isfinite(predictions).all()


def test_a_bondless_molecule_predicts_without_error():
    network = build_network()
    predictions = network(build_batch(["C"]))
    assert predictions.shape == (1, 1)
    assert torch.isfinite(predictions).all()


def test_predictions_do_not_depend_on_the_rest_of_the_batch():
    network = build_network().eval()
    with torch.no_grad():
        together = network(build_batch(SMILES))
        alone = torch.cat([network(build_batch([s])) for s in SMILES])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-5)


def test_predictions_do_not_depend_on_the_order_of_the_batch():
    network = build_network().eval()
    reversed_smiles = list(reversed(SMILES))
    with torch.no_grad():
        forward = network(build_batch(SMILES))
        backward = network(build_batch(reversed_smiles))
    torch.testing.assert_close(forward, backward.flip(0), atol=1e-5, rtol=1e-5)


def test_the_same_seed_gives_the_same_network():
    first = build_network().eval()
    second = build_network().eval()
    with torch.no_grad():
        batch = build_batch(SMILES)
        torch.testing.assert_close(first(batch), second(batch))


def test_enantiomers_get_different_predictions():
    network = build_network().eval()
    with torch.no_grad():
        predictions = network(build_batch(["C[C@@H](N)C(=O)O", "C[C@H](N)C(=O)O"]))
    assert not torch.allclose(predictions[0], predictions[1])


def test_depth_changes_the_result():
    shallow = build_network(message_passing_steps=1).eval()
    deep = build_network(message_passing_steps=4).eval()
    with torch.no_grad():
        batch = build_batch(SMILES)
        assert not torch.allclose(shallow(batch), deep(batch))


def test_gradients_reach_every_parameter():
    network = build_network(output_size=2)
    predictions = network(build_batch(SMILES))
    predictions.sum().backward()
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("aggregation", ["mean", "sum", "norm"])
def test_every_aggregation_runs(aggregation):
    network = build_network(aggregation=aggregation).eval()
    with torch.no_grad():
        predictions = network(build_batch(SMILES))
    assert torch.isfinite(predictions).all()


def test_output_size_must_be_positive():
    config = DirectedMessagePassingConfig(hidden_size=8)
    with pytest.raises(ValueError, match="output_size"):
        DirectedMessagePassingNetwork(config, output_size=0)


def test_config_rejects_unknown_fields():
    with pytest.raises(ValueError):
        DirectedMessagePassingConfig(hidden_siz=300)


def test_config_defaults_are_the_published_ones():
    config = DirectedMessagePassingConfig()
    assert config.hidden_size == 300
    assert config.message_passing_steps == 3
    assert config.dropout == 0.0
    assert config.feed_forward_layers == 2
