"""Check the CheMeleon import against the real ``chemprop`` package, number for number.

This needs an environment that holds both ``chemprop>=2.2.0`` and this library, which is not the
library's own environment (chemprop is deliberately not a dependency). For example::

    uv venv /some/scratch/chemprop_environment
    uv pip install --python /some/scratch/chemprop_environment/bin/python 'chemprop>=2.2.0' -e .
    /some/scratch/chemprop_environment/bin/python -I scripts/compare_chemeleon_with_chemprop.py \
        --checkpoint /some/scratch/download/chemeleon_mp.pt \
        --reference-output tests/data/chemeleon_reference.json

The reference embeddings follow ``chemeleon_fingerprint.py`` of the CheMeleon repository:
Chemprop's default molecule featuriser, ``BondMessagePassing`` built from the stored
hyperparameters, ``MeanAggregation``, read out through ``MPNN.fingerprint``.

``--reference-output`` writes Chemprop's features and a sample of its embeddings to a small
file, which the test suite then checks without needing chemprop installed.
"""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from rdkit import Chem

from molecular_mpnn import (
    ATOM_FEATURE_LENGTH,
    ChemeleonCheckpoint,
    DirectedMessagePassingEncoder,
    batch_molecular_graphs,
    load_chemeleon_encoder,
    molecular_graph_from_smiles,
    read_chemeleon_checkpoint,
)
from molecular_mpnn.chemeleon import chemprop_bond_column_per_library_column

#: Chosen to reach every feature block: stereocentres of both hands, both double bond
#: geometries, charges, a bondless molecule, disconnected fragments, a triple bond, aromatic
#: heterocycles, heavy halogens, hypervalent sulfur and phosphorus, an element outside the
#: atomic number list, a degree outside the degree list, a dative bond (a bond type outside
#: Chemprop's list, which exercises the "other bond type" column) and two large drugs.
COMPARISON_SMILES: tuple[str, ...] = (
    "C",
    "CCO",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "C[C@H](N)C(=O)O",
    "C[C@@H](N)C(=O)O",
    "F/C=C/F",
    "F/C=C\\F",
    "[NH4+]",
    "CC(=O)[O-].[Na+]",
    "CC#N",
    "Brc1ccccc1I",
    "CS(=O)(=O)N",
    "O=P(O)(O)O",
    "FS(F)(F)(F)(F)F",
    "C[Sn](C)(C)C",
    "[NH3]->[Cu+2]",
    "C[N+](C)(C)CC(=O)[O-]",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
    "CC(=O)O[C@H]1C(=O)[C@]2(C)[C@@H](O)C[C@H]3OC[C@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c2ccccc2)"
    "[C@]2(O)C[C@H](OC(=O)[C@H](O)[C@@H](NC(=O)c3ccccc3)c3ccccc3)C(C)=C1C2(C)C",
)

EMBEDDING_SAMPLE_STRIDE = 32


class MoleculeReference(BaseModel):
    """What real Chemprop produced for one molecule, compactly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    smiles: str
    #: Per atom, the columns Chemprop set to one (the mass column is kept apart).
    atom_feature_columns: list[list[int]]
    atom_mass_features: list[float]
    #: Per directed edge, the columns Chemprop set to one, in Chemprop's 14-column layout.
    bond_feature_columns: list[list[int]]
    edge_source_atoms: list[int]
    edge_target_atoms: list[int]
    #: Every ``EMBEDDING_SAMPLE_STRIDE``-th value of the CheMeleon embedding.
    embedding_sample: list[float]
    embedding_mean: float
    embedding_norm: float


class ChemeleonReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chemprop_version: str
    torch_version: str
    rdkit_version: str
    checkpoint_sha256: str
    embedding_sample_stride: int
    molecules: list[MoleculeReference]


class MoleculeComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    smiles: str
    atom_count: int
    atom_feature_difference: float
    bond_feature_difference: float
    other_bond_type_edges: int
    edge_order_identical: bool
    embedding_norm: float
    batched_difference: float
    single_molecule_difference: float
    double_precision_difference: float
    without_column_translation_difference: float


class ComparisonResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chemprop_version: str
    checkpoint_sha256: str
    molecules: list[MoleculeComparison]

    @property
    def maximum_absolute_difference(self) -> float:
        return max(
            max(molecule.batched_difference, molecule.single_molecule_difference)
            for molecule in self.molecules
        )

    @property
    def maximum_double_precision_difference(self) -> float:
        return max(molecule.double_precision_difference for molecule in self.molecules)

    @property
    def maximum_feature_difference(self) -> float:
        return max(
            max(molecule.atom_feature_difference, molecule.bond_feature_difference)
            for molecule in self.molecules
        )


def _maximum_absolute_difference(first: torch.Tensor, second: torch.Tensor) -> float:
    if first.shape != second.shape:
        raise ValueError(
            f"shapes differ: {tuple(first.shape)} and {tuple(second.shape)}"
        )
    if first.numel() == 0:
        return 0.0
    return float((first.double() - second.double()).abs().max())


def _library_embeddings(
    encoder: DirectedMessagePassingEncoder, smiles: list[str], dtype: torch.dtype
) -> torch.Tensor:
    batch = batch_molecular_graphs([molecular_graph_from_smiles(s) for s in smiles])
    if dtype == torch.float64:
        batch = type(batch)(
            atom_features=batch.atom_features.double(),
            edge_features=batch.edge_features.double(),
            edge_source_atoms=batch.edge_source_atoms,
            edge_target_atoms=batch.edge_target_atoms,
            reverse_edge_index=batch.reverse_edge_index,
            molecule_index_per_atom=batch.molecule_index_per_atom,
            molecule_count=batch.molecule_count,
        )
    with torch.no_grad():
        return encoder.to(dtype)(batch)


def _encoder_without_column_translation(
    checkpoint: ChemeleonCheckpoint,
) -> DirectedMessagePassingEncoder:
    """The mistake the import guards against: Chemprop's columns used in Chemprop's order.

    The published input projection is copied column for column and padded with a zero column
    at the end, which is what a width-only fix would do.
    """
    weights = read_chemeleon_checkpoint(checkpoint)
    chemprop_content = torch.load(
        checkpoint.path, map_location="cpu", weights_only=True
    )
    chemprop_weight = chemprop_content["state_dict"]["W_i.weight"]
    state = dict(weights.encoder_state)
    padded = torch.zeros_like(state["input_projection.weight"])
    padded[:, : chemprop_weight.shape[1]] = chemprop_weight
    state["input_projection.weight"] = padded
    encoder = DirectedMessagePassingEncoder(weights.config)
    encoder.load_state_dict(state, strict=True)
    return encoder.eval()


def compare(
    checkpoint: ChemeleonCheckpoint, smiles: list[str]
) -> tuple[ComparisonResult, ChemeleonReference]:
    # Imported here so that the models above can be loaded where chemprop is not installed.
    from chemprop import featurizers  # ty: ignore[import-not-found]
    from chemprop import nn as chemprop_nn  # ty: ignore[import-not-found]
    from chemprop.data import BatchMolGraph  # ty: ignore[import-not-found]
    from chemprop.models import MPNN  # ty: ignore[import-not-found]

    weights = read_chemeleon_checkpoint(checkpoint)
    chemprop_content = torch.load(
        checkpoint.path, map_location="cpu", weights_only=True
    )
    message_passing = chemprop_nn.BondMessagePassing(
        **chemprop_content["hyper_parameters"]
    )
    message_passing.load_state_dict(chemprop_content["state_dict"])
    chemprop_model = MPNN(
        message_passing=message_passing,
        agg=chemprop_nn.MeanAggregation(),
        predictor=chemprop_nn.RegressionFFN(input_dim=message_passing.output_dim),
    ).eval()
    chemprop_featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    def chemprop_graph(one_smiles: str):
        return chemprop_featurizer(Chem.MolFromSmiles(one_smiles))

    def chemprop_embeddings(some_smiles: list[str], dtype: torch.dtype) -> torch.Tensor:
        graph_batch = BatchMolGraph([chemprop_graph(s) for s in some_smiles])
        if dtype == torch.float64:
            graph_batch.V = graph_batch.V.double()
            graph_batch.E = graph_batch.E.double()
        with torch.no_grad():
            return chemprop_model.to(dtype).fingerprint(graph_batch)

    library_encoder = load_chemeleon_encoder(checkpoint=checkpoint).eval()
    untranslated_encoder = _encoder_without_column_translation(checkpoint)
    bond_columns = chemprop_bond_column_per_library_column()
    other_bond_type_column = bond_columns.index(None)
    library_columns_in_chemprop_order = [
        bond_columns.index(chemprop_column)
        for chemprop_column in range(len(bond_columns) - 1)
    ]

    chemprop_double = chemprop_embeddings(smiles, torch.float64)
    library_double = _library_embeddings(library_encoder, smiles, torch.float64)
    chemprop_batched = chemprop_embeddings(smiles, torch.float32)
    library_batched = _library_embeddings(library_encoder, smiles, torch.float32)
    untranslated_batched = _library_embeddings(
        untranslated_encoder, smiles, torch.float32
    )

    comparisons: list[MoleculeComparison] = []
    references: list[MoleculeReference] = []
    for index, one_smiles in enumerate(smiles):
        chemprop_molecule_graph = chemprop_graph(one_smiles)
        chemprop_atoms = torch.as_tensor(chemprop_molecule_graph.V, dtype=torch.float64)
        chemprop_bonds = torch.as_tensor(chemprop_molecule_graph.E, dtype=torch.float64)
        chemprop_edges = np.asarray(chemprop_molecule_graph.edge_index)
        library_graph = molecular_graph_from_smiles(one_smiles)
        library_atoms = torch.from_numpy(library_graph.atom_features)
        library_bonds = torch.from_numpy(library_graph.edge_features)

        chemprop_single = chemprop_embeddings([one_smiles], torch.float32)
        library_single = _library_embeddings(
            library_encoder, [one_smiles], torch.float32
        )
        comparisons.append(
            MoleculeComparison(
                smiles=one_smiles,
                atom_count=library_graph.atom_count,
                atom_feature_difference=_maximum_absolute_difference(
                    chemprop_atoms, library_atoms
                ),
                bond_feature_difference=_maximum_absolute_difference(
                    chemprop_bonds.reshape(-1, len(bond_columns) - 1),
                    library_bonds[:, library_columns_in_chemprop_order],
                ),
                other_bond_type_edges=int(
                    library_bonds[:, other_bond_type_column].sum()
                ),
                edge_order_identical=bool(
                    np.array_equal(chemprop_edges[0], library_graph.edge_source_atoms)
                    and np.array_equal(
                        chemprop_edges[1], library_graph.edge_target_atoms
                    )
                ),
                embedding_norm=float(chemprop_batched[index].norm()),
                batched_difference=_maximum_absolute_difference(
                    chemprop_batched[index], library_batched[index]
                ),
                single_molecule_difference=_maximum_absolute_difference(
                    chemprop_single[0], library_single[0]
                ),
                double_precision_difference=_maximum_absolute_difference(
                    chemprop_double[index], library_double[index]
                ),
                without_column_translation_difference=_maximum_absolute_difference(
                    chemprop_batched[index], untranslated_batched[index]
                ),
            )
        )

        mass_column = ATOM_FEATURE_LENGTH - 1
        references.append(
            MoleculeReference(
                smiles=one_smiles,
                atom_feature_columns=[
                    torch.nonzero(row[:mass_column]).flatten().tolist()
                    for row in chemprop_atoms
                ],
                atom_mass_features=chemprop_atoms[:, mass_column].tolist(),
                bond_feature_columns=[
                    torch.nonzero(row).flatten().tolist() for row in chemprop_bonds
                ],
                edge_source_atoms=chemprop_edges[0].tolist(),
                edge_target_atoms=chemprop_edges[1].tolist(),
                embedding_sample=chemprop_double[index][
                    ::EMBEDDING_SAMPLE_STRIDE
                ].tolist(),
                embedding_mean=float(chemprop_double[index].mean()),
                embedding_norm=float(chemprop_double[index].norm()),
            )
        )

    chemprop_version = metadata.version("chemprop")
    return (
        ComparisonResult(
            chemprop_version=chemprop_version,
            checkpoint_sha256=weights.sha256,
            molecules=comparisons,
        ),
        ChemeleonReference(
            chemprop_version=chemprop_version,
            torch_version=torch.__version__,
            rdkit_version=metadata.version("rdkit"),
            checkpoint_sha256=weights.sha256,
            embedding_sample_stride=EMBEDDING_SAMPLE_STRIDE,
            molecules=references,
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-output", type=Path, default=None)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help="largest single precision embedding difference that still counts as agreement",
    )
    arguments = parser.parse_args()

    result, reference = compare(
        ChemeleonCheckpoint(path=arguments.checkpoint), list(COMPARISON_SMILES)
    )
    print(f"chemprop {result.chemprop_version}, checkpoint {result.checkpoint_sha256}")
    print(
        "atoms  features  other-type  edge-order  norm     batched   single    double    "
        "untranslated  smiles"
    )
    for molecule in result.molecules:
        print(
            f"{molecule.atom_count:5d}  "
            f"{max(molecule.atom_feature_difference, molecule.bond_feature_difference):8.1e}  "
            f"{molecule.other_bond_type_edges:10d}  "
            f"{molecule.edge_order_identical!s:10}  "
            f"{molecule.embedding_norm:7.3f}  "
            f"{molecule.batched_difference:8.1e}  "
            f"{molecule.single_molecule_difference:8.1e}  "
            f"{molecule.double_precision_difference:8.1e}  "
            f"{molecule.without_column_translation_difference:12.1e}  "
            f"{molecule.smiles[:60]}"
        )
    print(
        f"maximum feature difference:              {result.maximum_feature_difference:.3e}"
    )
    print(
        f"maximum embedding difference, float32:   {result.maximum_absolute_difference:.3e}"
    )
    print(
        "maximum embedding difference, float64:   "
        f"{result.maximum_double_precision_difference:.3e}"
    )

    if arguments.reference_output is not None:
        arguments.reference_output.parent.mkdir(parents=True, exist_ok=True)
        arguments.reference_output.write_text(reference.model_dump_json() + "\n")
        print(f"reference written to {arguments.reference_output}")

    agrees = (
        result.maximum_feature_difference == 0.0
        and result.maximum_absolute_difference <= arguments.tolerance
    )
    print("AGREES" if agrees else "DOES NOT AGREE")
    return 0 if agrees else 1


if __name__ == "__main__":
    sys.exit(main())
