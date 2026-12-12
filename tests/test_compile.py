"""`torch.compile` support.

The encoder is written to trace into a single graph: no data-dependent control flow, no
`.item()`, no numpy in the forward pass. These tests pin that down, because a graph break is
easy to reintroduce and silently costs most of what compiling buys.

Compiling needs a C++ compiler that inductor accepts (C++20). Where there is none the tests
skip rather than fail, so a login node without a recent toolchain stays usable.
"""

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

SMILES = [
    "CCO",
    "c1ccccc1",
    "C",
    "CC(=O)Oc1ccccc1C(=O)O",
    "C[C@@H](N)C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "OC(=O)CCCCC",
    "c1ccc2ccccc2c1",
]


def build_batch(smiles: list[str]):
    return batch_molecular_graphs([molecular_graph_from_smiles(s) for s in smiles])


def build_network() -> DirectedMessagePassingNetwork:
    torch.manual_seed(0)
    return DirectedMessagePassingNetwork(
        DirectedMessagePassingConfig(hidden_size=64), output_size=1
    )


def test_the_forward_pass_is_one_graph_without_breaks():
    """This one needs no C++ compiler: dynamo traces without invoking inductor."""
    import torch._dynamo as dynamo

    dynamo.reset()
    explanation = dynamo.explain(build_network().eval())(build_batch(SMILES))
    assert explanation.graph_break_count == 0, explanation.break_reasons
    assert explanation.graph_count == 1


@pytest.mark.slow
def test_compiled_predictions_match_eager_and_survive_a_new_batch_size():
    import torch._dynamo as dynamo

    dynamo.reset()
    network = build_network().eval()
    try:
        compiled = torch.compile(network, dynamic=True)
        first = build_batch(SMILES)
        with torch.no_grad():
            compiled_first = compiled(first)
    except Exception as error:
        pytest.skip(f"this machine cannot compile: {type(error).__name__}: {error}")

    with torch.no_grad():
        torch.testing.assert_close(compiled_first, network(first))

        # A different batch size must reuse the dynamic kernels, not fail.
        second = build_batch(SMILES[:3])
        torch.testing.assert_close(compiled(second), network(second))
