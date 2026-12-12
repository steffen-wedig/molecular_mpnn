"""Atom and bond features, and the directed-edge graph the message passing runs on.

The feature set follows Chemprop's multi-hot featuriser: every categorical feature is a
one-hot vector with one extra slot for values outside the listed choices, so an unusual atom
degrades to the "other" slot instead of raising.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem

ATOMIC_NUMBER_CHOICES: tuple[int, ...] = (*range(1, 37), 53)
TOTAL_DEGREE_CHOICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
FORMAL_CHARGE_CHOICES: tuple[int, ...] = (-1, -2, 1, 2, 0)
CHIRAL_TAG_CHOICES: tuple[int, ...] = (0, 1, 2, 3)
TOTAL_HYDROGEN_CHOICES: tuple[int, ...] = (0, 1, 2, 3, 4)
HYBRIDIZATION_CHOICES: tuple[Chem.rdchem.HybridizationType, ...] = (
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP2D,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
BOND_TYPE_CHOICES: tuple[Chem.rdchem.BondType, ...] = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
BOND_STEREO_CHOICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)

ATOM_FEATURE_LENGTH = (
    len(ATOMIC_NUMBER_CHOICES)
    + len(TOTAL_DEGREE_CHOICES)
    + len(FORMAL_CHARGE_CHOICES)
    + len(CHIRAL_TAG_CHOICES)
    + len(TOTAL_HYDROGEN_CHOICES)
    + len(HYBRIDIZATION_CHOICES)
    + 6  # one "other" slot for each of the six categorical features above
    + 2  # aromatic flag, scaled mass
)
# 15, where Chemprop 2.3.1's is 14: it gives bond type no "other" slot, we do. Verified over
# 3,220 molecules of freesolv, esol and bace that the slot is never set, so it is an always-zero
# input column and the two featurisers are numerically identical once columns are matched. The
# atom features are 72 in both, column for column, chiral tag included.
BOND_FEATURE_LENGTH = (
    1  # null-bond flag, kept so that a bondless molecule has a well-defined width
    + len(BOND_TYPE_CHOICES)
    + len(BOND_STEREO_CHOICES)
    + 2  # "other" slot for the two categorical features above
    + 2  # conjugated flag, ring flag
)


class FeaturizationError(ValueError):
    """A SMILES string that RDKit refuses to parse."""


def _one_hot(value: object, choices: tuple[object, ...]) -> list[float]:
    """One-hot over ``choices`` with a trailing slot for anything else."""
    encoded = [0.0] * (len(choices) + 1)
    try:
        encoded[choices.index(value)] = 1.0
    except ValueError:
        encoded[-1] = 1.0
    return encoded


def atom_features(atom: Chem.Atom) -> list[float]:
    return [
        *_one_hot(atom.GetAtomicNum(), ATOMIC_NUMBER_CHOICES),
        *_one_hot(atom.GetTotalDegree(), TOTAL_DEGREE_CHOICES),
        *_one_hot(atom.GetFormalCharge(), FORMAL_CHARGE_CHOICES),
        *_one_hot(int(atom.GetChiralTag()), CHIRAL_TAG_CHOICES),
        *_one_hot(int(atom.GetTotalNumHs()), TOTAL_HYDROGEN_CHOICES),
        *_one_hot(atom.GetHybridization(), HYBRIDIZATION_CHOICES),
        1.0 if atom.GetIsAromatic() else 0.0,
        0.01 * atom.GetMass(),
    ]


def bond_features(bond: Chem.Bond) -> list[float]:
    return [
        0.0,
        *_one_hot(bond.GetBondType(), BOND_TYPE_CHOICES),
        *_one_hot(int(bond.GetStereo()), BOND_STEREO_CHOICES),
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
    ]


@dataclass(frozen=True)
class MolecularGraph:
    """One molecule as directed edges.

    Every bond contributes two directed edges, which sit next to each other, so the edge at
    ``2 * k`` and the edge at ``2 * k + 1`` are the two directions of bond ``k``. The message
    passing needs that pairing to subtract the reverse edge.
    """

    atom_features: np.ndarray  # (atoms, ATOM_FEATURE_LENGTH)
    edge_features: np.ndarray  # (edges, BOND_FEATURE_LENGTH)
    edge_source_atoms: np.ndarray  # (edges,)
    edge_target_atoms: np.ndarray  # (edges,)

    @property
    def atom_count(self) -> int:
        return int(self.atom_features.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edge_features.shape[0])


def molecular_graph_from_smiles(
    smiles: str, *, keep_hydrogens: bool = False
) -> MolecularGraph:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise FeaturizationError(f"RDKit could not parse the SMILES string {smiles!r}")
    if keep_hydrogens:
        molecule = Chem.AddHs(molecule)
    return molecular_graph_from_molecule(molecule)


def molecular_graph_from_molecule(molecule: Chem.Mol) -> MolecularGraph:
    atoms = np.array(
        [atom_features(atom) for atom in molecule.GetAtoms()],
        dtype=np.float32,
    ).reshape(molecule.GetNumAtoms(), ATOM_FEATURE_LENGTH)

    edge_feature_rows: list[list[float]] = []
    source_atoms: list[int] = []
    target_atoms: list[int] = []
    for bond in molecule.GetBonds():
        features = bond_features(bond)
        begin_index = bond.GetBeginAtomIdx()
        end_index = bond.GetEndAtomIdx()
        edge_feature_rows.append(features)
        source_atoms.append(begin_index)
        target_atoms.append(end_index)
        edge_feature_rows.append(list(features))
        source_atoms.append(end_index)
        target_atoms.append(begin_index)

    edges = np.array(edge_feature_rows, dtype=np.float32).reshape(
        len(edge_feature_rows), BOND_FEATURE_LENGTH
    )
    return MolecularGraph(
        atom_features=atoms,
        edge_features=edges,
        edge_source_atoms=np.array(source_atoms, dtype=np.int64),
        edge_target_atoms=np.array(target_atoms, dtype=np.int64),
    )


@dataclass(frozen=True)
class BatchedMolecularGraph:
    """Several molecules concatenated into one disconnected graph.

    ``reverse_edge_index`` maps each directed edge to the opposite direction of the same bond.
    ``molecule_index_per_atom`` says which molecule each atom belongs to, for the readout.
    """

    atom_features: torch.Tensor  # (atoms, ATOM_FEATURE_LENGTH)
    edge_features: torch.Tensor  # (edges, BOND_FEATURE_LENGTH)
    edge_source_atoms: torch.Tensor  # (edges,)
    edge_target_atoms: torch.Tensor  # (edges,)
    reverse_edge_index: torch.Tensor  # (edges,)
    molecule_index_per_atom: torch.Tensor  # (atoms,)
    molecule_count: int

    def to(self, device: torch.device | str) -> BatchedMolecularGraph:
        return BatchedMolecularGraph(
            atom_features=self.atom_features.to(device),
            edge_features=self.edge_features.to(device),
            edge_source_atoms=self.edge_source_atoms.to(device),
            edge_target_atoms=self.edge_target_atoms.to(device),
            reverse_edge_index=self.reverse_edge_index.to(device),
            molecule_index_per_atom=self.molecule_index_per_atom.to(device),
            molecule_count=self.molecule_count,
        )


def batch_molecular_graphs(graphs: list[MolecularGraph]) -> BatchedMolecularGraph:
    if not graphs:
        raise ValueError("cannot batch an empty list of molecular graphs")

    atom_feature_blocks: list[np.ndarray] = []
    edge_feature_blocks: list[np.ndarray] = []
    source_blocks: list[np.ndarray] = []
    target_blocks: list[np.ndarray] = []
    reverse_blocks: list[np.ndarray] = []
    molecule_index_blocks: list[np.ndarray] = []

    atom_offset = 0
    edge_offset = 0
    for molecule_index, graph in enumerate(graphs):
        atom_feature_blocks.append(graph.atom_features)
        edge_feature_blocks.append(graph.edge_features)
        source_blocks.append(graph.edge_source_atoms + atom_offset)
        target_blocks.append(graph.edge_target_atoms + atom_offset)

        # Directions of one bond are adjacent, so the reverse of edge 2k is 2k+1 and back.
        local_edges = np.arange(graph.edge_count, dtype=np.int64)
        reverse_blocks.append(edge_offset + (local_edges ^ 1))

        molecule_index_blocks.append(
            np.full(graph.atom_count, molecule_index, dtype=np.int64)
        )
        atom_offset += graph.atom_count
        edge_offset += graph.edge_count

    empty_atoms = np.zeros((0, ATOM_FEATURE_LENGTH), dtype=np.float32)
    empty_edges = np.zeros((0, BOND_FEATURE_LENGTH), dtype=np.float32)
    return BatchedMolecularGraph(
        atom_features=torch.from_numpy(
            np.concatenate(atom_feature_blocks) if atom_offset else empty_atoms
        ),
        edge_features=torch.from_numpy(
            np.concatenate(edge_feature_blocks) if edge_offset else empty_edges
        ),
        edge_source_atoms=torch.from_numpy(
            np.concatenate(source_blocks).astype(np.int64)
        ),
        edge_target_atoms=torch.from_numpy(
            np.concatenate(target_blocks).astype(np.int64)
        ),
        reverse_edge_index=torch.from_numpy(
            np.concatenate(reverse_blocks).astype(np.int64)
        ),
        molecule_index_per_atom=torch.from_numpy(np.concatenate(molecule_index_blocks)),
        molecule_count=len(graphs),
    )
