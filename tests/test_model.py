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
    """The chiral tag must reach the output, not merely the features.

    The margin is asserted as "not bit-identical" rather than through `allclose`, because the
    network here is untrained: how far apart two enantiomers land is a property of the random
    weights, not of the architecture. Under `norm` aggregation the gap is ~6e-7, within
    `allclose`'s default tolerance, which would make a tolerance-based assertion pass or fail
    on luck. What the architecture guarantees is that the information is not discarded.
    """
    network = build_network().eval()
    with torch.no_grad():
        predictions = network(build_batch(["C[C@@H](N)C(=O)O", "C[C@H](N)C(=O)O"]))
    assert (predictions[0] - predictions[1]).abs().item() > 0.0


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


def test_config_defaults_are_chemprop_2_3_1s():
    """Not Chemprop v1's: it used `mean` aggregation and batch size 50, 2.x uses `norm` and 64."""
    config = DirectedMessagePassingConfig()
    assert config.hidden_size == 300
    assert config.message_passing_steps == 3
    assert config.dropout == 0.0
    assert config.feed_forward_layers == 2
    assert config.aggregation == "norm"
    assert config.aggregation_norm == 100.0
    assert config.activation_negative_slope == 0.0


def test_the_residual_added_each_step_is_the_pre_activation_projection():
    """Pin the H_0 convention of Yang et al., which no shape check can catch.

    Chemprop adds the un-activated input projection at every message passing step and
    applies the activation to the sum. Adding the activated tensor instead is a damped,
    non-negative residual: measured against chemprop 2.3.1 with tied weights it moved the
    atom states by 5.9e-2 and cost 4.7 pooled seed standard deviations of FreeSolv RMSE
    under chemprop's own defaults. This test recomputes the encoder by hand and would fail
    if the two tensors were swapped.
    """
    torch.manual_seed(0)
    config = DirectedMessagePassingConfig(hidden_size=4, message_passing_steps=3)
    network = DirectedMessagePassingNetwork(config, output_size=1).eval()
    encoder = network.encoder
    batch = build_batch(["CCO", "c1ccccc1"])

    atoms = batch.atom_features
    source, target = batch.edge_source_atoms, batch.edge_target_atoms
    reverse = batch.reverse_edge_index
    relu = torch.nn.functional.relu

    with torch.no_grad():
        initial = encoder.input_projection(
            torch.cat([atoms[source], batch.edge_features], 1)
        )
        edges = relu(initial)
        for _ in range(config.message_passing_steps - 1):
            incoming = torch.zeros(atoms.shape[0], config.hidden_size).index_add(
                0, target, edges
            )
            edges = relu(
                initial + encoder.message_projection(incoming[source] - edges[reverse])
            )
        messages = torch.zeros(atoms.shape[0], config.hidden_size).index_add(
            0, target, edges
        )
        expected_atoms = relu(
            encoder.output_projection(torch.cat([atoms, messages], 1))
        )

        # Chemprop 2.x pools by sum / aggregation_norm, which is this config's default.
        assert config.aggregation == "norm"
        expected = (
            torch.zeros(batch.molecule_count, config.hidden_size).index_add(
                0, batch.molecule_index_per_atom, expected_atoms
            )
            / config.aggregation_norm
        )

        torch.testing.assert_close(encoder(batch), expected)


def test_the_default_activation_is_plain_relu():
    assert DirectedMessagePassingConfig().activation_negative_slope == 0.0
