"""A small, dependency-light directed message passing network (Yang et al. 2019).

This is the Chemprop architecture, not the Chemprop package: it carries the model, the
featuriser and the masked losses, and nothing of the command-line interface, the data
splitting or the hyperparameter search. It depends on torch, RDKit, numpy and pydantic.
"""

from molecular_mpnn.chemeleon import (
    CHEMELEON_CHECKPOINT_SHA256,
    CHEMELEON_CHECKPOINT_URL,
    CHEMELEON_CONFIG,
    ChemeleonCheckpoint,
    ChemeleonCheckpointError,
    ImportedEncoderWeights,
    download_chemeleon_checkpoint,
    load_chemeleon_encoder,
    load_chemeleon_network,
    read_chemeleon_checkpoint,
)
from molecular_mpnn.featurization import (
    ATOM_FEATURE_LENGTH,
    BOND_FEATURE_LENGTH,
    BatchedMolecularGraph,
    FeaturizationError,
    MolecularGraph,
    batch_molecular_graphs,
    molecular_graph_from_molecule,
    molecular_graph_from_smiles,
)
from molecular_mpnn.losses import (
    NoLabelledEntriesError,
    masked_binary_cross_entropy,
    masked_cross_entropy,
    masked_mean_squared_error,
)
from molecular_mpnn.model import (
    DirectedMessagePassingConfig,
    DirectedMessagePassingEncoder,
    DirectedMessagePassingNetwork,
)

__all__ = [
    "ATOM_FEATURE_LENGTH",
    "BOND_FEATURE_LENGTH",
    "CHEMELEON_CHECKPOINT_SHA256",
    "CHEMELEON_CHECKPOINT_URL",
    "CHEMELEON_CONFIG",
    "BatchedMolecularGraph",
    "ChemeleonCheckpoint",
    "ChemeleonCheckpointError",
    "DirectedMessagePassingConfig",
    "DirectedMessagePassingEncoder",
    "DirectedMessagePassingNetwork",
    "FeaturizationError",
    "ImportedEncoderWeights",
    "MolecularGraph",
    "NoLabelledEntriesError",
    "batch_molecular_graphs",
    "download_chemeleon_checkpoint",
    "load_chemeleon_encoder",
    "load_chemeleon_network",
    "masked_binary_cross_entropy",
    "masked_cross_entropy",
    "masked_mean_squared_error",
    "molecular_graph_from_molecule",
    "molecular_graph_from_smiles",
    "read_chemeleon_checkpoint",
]
