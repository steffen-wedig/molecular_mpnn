from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from molecular_mpnn.featurization import (
    ATOM_FEATURE_LENGTH,
    BOND_FEATURE_LENGTH,
    FeaturizationError,
    batch_molecular_graphs,
    molecular_graph_from_smiles,
)

ETHANOL = "CCO"
BENZENE = "c1ccccc1"
METHANE = "C"
ALANINE_R = "C[C@@H](N)C(=O)O"
ALANINE_S = "C[C@H](N)C(=O)O"


def test_graph_shapes_match_the_molecule():
    graph = molecular_graph_from_smiles(ETHANOL)
    assert graph.atom_count == 3
    assert graph.edge_count == 4  # two bonds, both directions
    assert graph.atom_features.shape == (3, ATOM_FEATURE_LENGTH)
    assert graph.edge_features.shape == (4, BOND_FEATURE_LENGTH)


def test_every_bond_contributes_both_directions():
    graph = molecular_graph_from_smiles(BENZENE)
    pairs = set(
        zip(
            graph.edge_source_atoms.tolist(),
            graph.edge_target_atoms.tolist(),
            strict=True,
        )
    )
    for source, target in pairs:
        assert (target, source) in pairs


def test_bondless_molecule_has_no_edges():
    graph = molecular_graph_from_smiles(METHANE)
    assert graph.atom_count == 1
    assert graph.edge_count == 0


def test_unparseable_smiles_raises():
    with pytest.raises(FeaturizationError):
        molecular_graph_from_smiles("this is not a molecule")


def test_enantiomers_differ_in_the_atom_features():
    left = molecular_graph_from_smiles(ALANINE_R)
    right = molecular_graph_from_smiles(ALANINE_S)
    assert not np.array_equal(left.atom_features, right.atom_features)


def test_hydrogens_are_implicit_unless_asked_for():
    implicit = molecular_graph_from_smiles(ETHANOL)
    explicit = molecular_graph_from_smiles(ETHANOL, keep_hydrogens=True)
    assert explicit.atom_count > implicit.atom_count


def test_unlisted_element_lands_in_the_other_slot():
    # Uranium is outside ATOMIC_NUMBER_CHOICES and must not raise.
    graph = molecular_graph_from_molecule_smiles("[U]")
    assert graph.atom_count == 1


def molecular_graph_from_molecule_smiles(smiles: str):
    molecule = Chem.MolFromSmiles(smiles)
    assert molecule is not None
    from molecular_mpnn.featurization import molecular_graph_from_molecule

    return molecular_graph_from_molecule(molecule)


def test_batching_offsets_atom_indices_and_pairs_reverse_edges():
    graphs = [molecular_graph_from_smiles(s) for s in (ETHANOL, METHANE, BENZENE)]
    batch = batch_molecular_graphs(graphs)

    assert batch.molecule_count == 3
    assert int(batch.atom_features.shape[0]) == sum(g.atom_count for g in graphs)
    assert int(batch.edge_features.shape[0]) == sum(g.edge_count for g in graphs)

    # The reverse of the reverse is the edge itself, and it is never the edge itself.
    reverse = batch.reverse_edge_index
    assert reverse[reverse].tolist() == list(range(int(reverse.shape[0])))
    assert bool((reverse != torch.arange(int(reverse.shape[0]))).all())

    # A reverse edge really runs the other way.
    sources = batch.edge_source_atoms
    targets = batch.edge_target_atoms
    assert sources[reverse].tolist() == targets.tolist()

    # Each atom belongs to exactly one molecule, in order.
    counts = np.bincount(batch.molecule_index_per_atom.numpy(), minlength=3)
    assert counts.tolist() == [g.atom_count for g in graphs]


def test_batching_an_empty_list_raises():
    with pytest.raises(ValueError, match="empty"):
        batch_molecular_graphs([])
