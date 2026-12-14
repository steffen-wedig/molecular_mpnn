"""A small, dependency-light directed message passing network (Yang et al. 2019).

This is the Chemprop architecture, not the Chemprop package: it carries the model, the
featuriser and the masked losses, and nothing of the command-line interface, the data
splitting or the hyperparameter search. It depends on torch, RDKit, numpy, pydantic,
safetensors and PyYAML, the last two for reading and writing checkpoints.
"""

from molecular_mpnn.chemeleon import (
    CHEMELEON_CHECKPOINT_SHA256,
    CHEMELEON_CHECKPOINT_URL,
    CHEMELEON_CONFIG,
    SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY,
    ChemeleonCheckpoint,
    ChemeleonCheckpointError,
    ImportedEncoderWeights,
    download_chemeleon_checkpoint,
    load_chemeleon_encoder,
    load_chemeleon_network,
    read_chemeleon_checkpoint,
    read_shipped_chemeleon_weights,
    write_chemeleon_checkpoint,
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
from molecular_mpnn.persistence import (
    CheckpointError,
    CheckpointManifest,
    CheckpointWeights,
    ChempropImportProvenance,
    EncoderContents,
    LoadedCheckpoint,
    NetworkContents,
    UnrecordedProvenance,
    WrittenCheckpoint,
    read_checkpoint,
    read_checkpoint_manifest,
    read_checkpoint_weights,
    write_checkpoint,
)

__all__ = [
    "ATOM_FEATURE_LENGTH",
    "BOND_FEATURE_LENGTH",
    "CHEMELEON_CHECKPOINT_SHA256",
    "CHEMELEON_CHECKPOINT_URL",
    "CHEMELEON_CONFIG",
    "SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY",
    "BatchedMolecularGraph",
    "CheckpointError",
    "CheckpointManifest",
    "CheckpointWeights",
    "ChemeleonCheckpoint",
    "ChemeleonCheckpointError",
    "ChempropImportProvenance",
    "DirectedMessagePassingConfig",
    "DirectedMessagePassingEncoder",
    "DirectedMessagePassingNetwork",
    "EncoderContents",
    "FeaturizationError",
    "ImportedEncoderWeights",
    "LoadedCheckpoint",
    "MolecularGraph",
    "NetworkContents",
    "NoLabelledEntriesError",
    "UnrecordedProvenance",
    "WrittenCheckpoint",
    "batch_molecular_graphs",
    "download_chemeleon_checkpoint",
    "load_chemeleon_encoder",
    "load_chemeleon_network",
    "masked_binary_cross_entropy",
    "masked_cross_entropy",
    "masked_mean_squared_error",
    "molecular_graph_from_molecule",
    "molecular_graph_from_smiles",
    "read_checkpoint",
    "read_checkpoint_manifest",
    "read_checkpoint_weights",
    "read_chemeleon_checkpoint",
    "read_shipped_chemeleon_weights",
    "write_checkpoint",
    "write_chemeleon_checkpoint",
]
