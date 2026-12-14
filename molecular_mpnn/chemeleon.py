"""Initialise the encoder from the CheMeleon pretrained weights (Burns et al. 2026).

CheMeleon is a Chemprop ``BondMessagePassing`` block pretrained on one million PubChem molecules
to regress 1613 Mordred descriptors. Only that block is published (Zenodo record 15460715, the
pretraining head is discarded), as a file holding Chemprop's constructor arguments and a state
dictionary of four tensors.

The weights do not drop into this library unchanged, because the two featurisers lay the bond
columns out differently:

==================  ==================================================  =====
featuriser          bond columns                                        width
==================  ==================================================  =====
Chemprop            null, bond type, conjugated, ring, stereo           14
this library        null, bond type, other bond type, stereo,           15
                    conjugated, ring
==================  ==================================================  =====

The import therefore permutes the bond columns of the input projection and inserts a zero
column for the "other bond type" slot. The zero column is exact, not an approximation: Chemprop
encodes a bond type outside its list as no bond type bit at all, so that slot contributes
nothing there either. The atom columns are identical in both featurisers and are copied as they
are. Aggregation is not stored in the file; the paper and the reference code both use the mean.

The translated weights ship with this library, as a checkpoint in the library's own format
(:mod:`molecular_mpnn.persistence`) under ``molecular_mpnn/pretrained/chemeleon``:
``weights.safetensors``, ``config.yaml`` and the licence of the published weights. That
checkpoint is what :func:`load_chemeleon_encoder` and :func:`load_chemeleon_network` read by
default, so neither needs a download or a network connection. Its input projection is already
in this library's bond column order; it is not Chemprop's ``W_i`` and must not be fed
Chemprop's features. Reading the published ``chemeleon_mp.pt`` itself
(:func:`read_chemeleon_checkpoint`) remains, as the route by which the shipped checkpoint was
made (:func:`write_chemeleon_checkpoint`) and can be made again.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from molecular_mpnn.featurization import (
    ATOM_FEATURE_LENGTH,
    BOND_FEATURE_LENGTH,
    BOND_STEREO_CHOICES,
    BOND_TYPE_CHOICES,
)
from molecular_mpnn.model import (
    DirectedMessagePassingConfig,
    DirectedMessagePassingEncoder,
    DirectedMessagePassingNetwork,
)
from molecular_mpnn.persistence import (
    CheckpointError,
    ChempropImportProvenance,
    EncoderContents,
    WrittenCheckpoint,
    file_sha256,
    read_checkpoint_weights,
    write_checkpoint,
)

CHEMELEON_CHECKPOINT_FILE_NAME = "chemeleon_mp.pt"
#: Version 2 of the Zenodo record (concept accession 10.5281/zenodo.15426600), the file that
#: Chemprop itself downloads for ``--from-foundation CheMeleon``.
CHEMELEON_CHECKPOINT_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
CHEMELEON_CHECKPOINT_SHA256 = (
    "c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651"
)

#: The translated weights as they ship with the library: ``weights.safetensors``,
#: ``config.yaml`` and ``LICENSE``.
SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY = (
    Path(__file__).resolve().parent / "pretrained" / "chemeleon"
)
CHEMELEON_LICENSE_FILE_NAME = "LICENSE"
CHEMELEON_LICENSE = "MIT"
CHEMELEON_COPYRIGHT_NOTICE = "Copyright (c) 2025 Jackson Burns"
CHEMELEON_CITATION = (
    "Burns et al., J. Chem. Inf. Model. 2026, 66, 10692-10701 "
    "(preprint https://doi.org/10.48550/arXiv.2506.15792). "
    "Weights: Zenodo record 15460715, https://doi.org/10.5281/zenodo.15460715."
)

#: The bond columns of the two featurisers, in order. Chemprop has no "other bond type" slot.
LIBRARY_BOND_COLUMN_NAMES: tuple[str, ...] = (
    "no bond",
    "single",
    "double",
    "triple",
    "aromatic",
    "other bond type",
    "stereo none",
    "stereo any",
    "stereo Z",
    "stereo E",
    "stereo cis",
    "stereo trans",
    "other stereo",
    "conjugated",
    "in ring",
)
CHEMPROP_BOND_COLUMN_NAMES: tuple[str, ...] = (
    "no bond",
    "single",
    "double",
    "triple",
    "aromatic",
    "conjugated",
    "in ring",
    "stereo none",
    "stereo any",
    "stereo Z",
    "stereo E",
    "stereo cis",
    "stereo trans",
    "other stereo",
)

#: The settings that reproduce the published encoder: 2048 wide, six message passing
#: iterations, mean aggregation, no bias on the two message projections, plain ReLU, no
#: dropout. The head fields are left at the library defaults, which with this hidden size give
#: one 2048-wide hidden layer; the pretrained head is not published, so a head is always fresh.
CHEMELEON_CONFIG = DirectedMessagePassingConfig(
    hidden_size=2048,
    message_passing_steps=6,
    aggregation="mean",
    bias=False,
    dropout=0.0,
    activation_negative_slope=0.0,
)

#: Encoder fields that the pretrained weights fix. Dropout and the head are the caller's choice.
_ENCODER_FIELDS_FIXED_BY_WEIGHTS: tuple[str, ...] = (
    "hidden_size",
    "message_passing_steps",
    "aggregation",
    "bias",
    "activation_negative_slope",
)

_CHEMPROP_STATE_NAME_PER_LIBRARY_STATE_NAME: dict[str, str] = {
    "input_projection.weight": "W_i.weight",
    "input_projection.bias": "W_i.bias",
    "message_projection.weight": "W_h.weight",
    "message_projection.bias": "W_h.bias",
    "output_projection.weight": "W_o.weight",
    "output_projection.bias": "W_o.bias",
}


class ChemeleonCheckpointError(CheckpointError):
    """The checkpoint is missing, corrupted, or not the architecture this library implements."""


class ChemeleonCheckpoint(BaseModel):
    """Where the downloaded checkpoint lives and the digest it has to carry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["chemeleon"] = "chemeleon"
    path: Path
    #: ``None`` skips the integrity check, which is only sensible for a checkpoint of the same
    #: format that is not the published file (a retrained encoder, a test fixture).
    sha256: str | None = CHEMELEON_CHECKPOINT_SHA256


class ChempropMessagePassingHyperparameters(BaseModel):
    """The constructor arguments Chemprop stores next to the weights, under readable names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    atom_feature_length: int = Field(alias="d_v", gt=0)
    bond_feature_length: int = Field(alias="d_e", gt=0)
    hidden_size: int = Field(alias="d_h", gt=0)
    bias: bool
    depth: int = Field(gt=0)
    dropout: float = Field(ge=0.0, lt=1.0)
    activation: str
    undirected: bool
    atom_descriptor_length: int | None = Field(alias="d_vd")
    atom_descriptor_transform: None = Field(alias="V_d_transform")
    graph_transform: None


@dataclass(frozen=True)
class ImportedEncoderWeights:
    """Pretrained weights in this library's own layout, ready for ``load_state_dict``.

    ``sha256`` is the digest of the published ``chemeleon_mp.pt`` the weights were translated
    from, whether they were read from that file or from the shipped checkpoint.
    """

    config: DirectedMessagePassingConfig
    encoder_state: dict[str, torch.Tensor]
    sha256: str


def chemprop_bond_column_per_library_column() -> tuple[int | None, ...]:
    """For every bond column of this library, the Chemprop column that carries the same feature.

    ``None`` marks the "other bond type" slot, which Chemprop does not have.
    """
    bond_type_count = len(BOND_TYPE_CHOICES)
    stereo_slot_count = (
        len(BOND_STEREO_CHOICES) + 1
    )  # with its "other" slot, in both layouts

    chemprop_null_column = 0
    chemprop_bond_type_columns = range(1, 1 + bond_type_count)
    chemprop_conjugated_column = 1 + bond_type_count
    chemprop_ring_column = chemprop_conjugated_column + 1
    chemprop_stereo_columns = range(
        chemprop_ring_column + 1, chemprop_ring_column + 1 + stereo_slot_count
    )

    columns: tuple[int | None, ...] = (
        chemprop_null_column,
        *chemprop_bond_type_columns,
        None,
        *chemprop_stereo_columns,
        chemprop_conjugated_column,
        chemprop_ring_column,
    )
    if len(columns) != BOND_FEATURE_LENGTH:
        raise RuntimeError(
            f"the bond column map covers {len(columns)} columns but the featuriser produces "
            f"{BOND_FEATURE_LENGTH}; the featuriser changed and this map has to follow it"
        )
    return columns


def download_chemeleon_checkpoint(
    directory: Path,
    *,
    url: str = CHEMELEON_CHECKPOINT_URL,
    sha256: str | None = CHEMELEON_CHECKPOINT_SHA256,
) -> ChemeleonCheckpoint:
    """Fetch the checkpoint into ``directory`` and verify its digest.

    A file that is already there is verified and reused rather than fetched again. A download
    with the wrong digest is deleted, so a truncated file cannot be picked up by a later call.
    """
    path = directory / CHEMELEON_CHECKPOINT_FILE_NAME
    checkpoint = ChemeleonCheckpoint(path=path, sha256=sha256)
    if path.exists():
        _verify_digest(checkpoint)
        return checkpoint

    partial_path = path.with_name(path.name + ".partial")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, partial_path)
    except (OSError, urllib.error.URLError, ValueError) as error:
        partial_path.unlink(missing_ok=True)
        raise ChemeleonCheckpointError(
            f"could not download the CheMeleon checkpoint from {url}: {error}"
        ) from error

    try:
        _verify_digest(ChemeleonCheckpoint(path=partial_path, sha256=sha256))
    except ChemeleonCheckpointError:
        partial_path.unlink(missing_ok=True)
        raise
    partial_path.replace(path)
    return checkpoint


def read_chemeleon_checkpoint(
    checkpoint: ChemeleonCheckpoint,
) -> ImportedEncoderWeights:
    """Read the checkpoint and translate it into this library's parameter names and columns.

    The file is unpickled with ``weights_only=True``, so it can hold tensors and plain values
    and nothing that executes.
    """
    digest = _verify_digest(checkpoint)
    try:
        content = torch.load(checkpoint.path, map_location="cpu", weights_only=True)
    except Exception as error:  # the unpickler raises many types on a malformed file
        raise ChemeleonCheckpointError(
            f"{checkpoint.path} is not a readable weights-only torch checkpoint: {error}"
        ) from error

    if not isinstance(content, dict) or set(content) != {
        "hyper_parameters",
        "state_dict",
    }:
        found = sorted(content) if isinstance(content, dict) else type(content).__name__
        raise ChemeleonCheckpointError(
            f"{checkpoint.path} should hold exactly 'hyper_parameters' and 'state_dict', "
            f"found {found}"
        )
    try:
        hyperparameters = ChempropMessagePassingHyperparameters.model_validate(
            content["hyper_parameters"]
        )
    except ValidationError as error:
        raise ChemeleonCheckpointError(
            f"{checkpoint.path} carries hyperparameters this library cannot represent: {error}"
        ) from error

    config = _config_from_hyperparameters(hyperparameters)
    encoder_state = _translate_state(content["state_dict"], hyperparameters, config)
    return ImportedEncoderWeights(
        config=config, encoder_state=encoder_state, sha256=digest
    )


def read_shipped_chemeleon_weights() -> ImportedEncoderWeights:
    """The translated weights that ship with the library, verified against their manifest.

    Nothing is downloaded. The manifest has to describe the published encoder and name the
    published file as its source, so a checkpoint of some other model placed in the shipped
    directory is refused instead of being passed off as CheMeleon.

    Raises:
        CheckpointError: if the shipped files are missing, altered, or not CheMeleon.
    """
    weights = read_checkpoint_weights(SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY)
    manifest = weights.manifest
    provenance = manifest.provenance
    problems: list[str] = []
    if not isinstance(manifest.contents, EncoderContents):
        problems.append(f"it holds a {manifest.contents.kind}, not an encoder")
    if manifest.architecture != CHEMELEON_CONFIG:
        problems.append("its architecture is not the published one")
    if not isinstance(provenance, ChempropImportProvenance):
        problems.append("it does not record an import from Chemprop")
    else:
        if provenance.source_sha256 != CHEMELEON_CHECKPOINT_SHA256:
            problems.append(
                f"its source digest is {provenance.source_sha256}, the published file has "
                f"{CHEMELEON_CHECKPOINT_SHA256}"
            )
        if tuple(provenance.chemprop_bond_column_per_library_column) != (
            chemprop_bond_column_per_library_column()
        ):
            problems.append(
                "its bond column map is not the one this featuriser needs; the featuriser "
                "changed and the checkpoint has to be converted again"
            )
    if problems or not isinstance(provenance, ChempropImportProvenance):
        raise ChemeleonCheckpointError(
            f"the checkpoint in {SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY} is not the shipped "
            "CheMeleon encoder: " + "; ".join(problems)
        )
    return ImportedEncoderWeights(
        config=manifest.architecture,
        encoder_state=weights.state,
        sha256=provenance.source_sha256,
    )


def write_chemeleon_checkpoint(
    checkpoint: ChemeleonCheckpoint, directory: Path
) -> WrittenCheckpoint:
    """Translate the published ``chemeleon_mp.pt`` and write it in the library's own format.

    This is how the shipped checkpoint was made (``scripts/convert_chemeleon_checkpoint.py``).
    The manifest records the source file, its licence, and that the input projection has been
    permuted into this library's bond column order.

    Raises:
        ChemeleonCheckpointError: as :func:`read_chemeleon_checkpoint`.
        CheckpointError: if the files cannot be written.
    """
    weights = read_chemeleon_checkpoint(checkpoint)
    encoder = DirectedMessagePassingEncoder(weights.config)
    encoder.load_state_dict(weights.encoder_state, strict=True)
    provenance = ChempropImportProvenance(
        name="CheMeleon",
        source_url=CHEMELEON_CHECKPOINT_URL,
        source_file_name=CHEMELEON_CHECKPOINT_FILE_NAME,
        source_sha256=weights.sha256,
        license=CHEMELEON_LICENSE,
        copyright_notice=CHEMELEON_COPYRIGHT_NOTICE,
        license_file_name=CHEMELEON_LICENSE_FILE_NAME,
        citation=CHEMELEON_CITATION,
        chemprop_bond_column_per_library_column=list(
            chemprop_bond_column_per_library_column()
        ),
        library_bond_column_names=list(LIBRARY_BOND_COLUMN_NAMES),
        chemprop_bond_column_names=list(CHEMPROP_BOND_COLUMN_NAMES),
        note=(
            "These are not Chemprop's tensors unchanged. input_projection.weight is "
            "Chemprop's W_i with its 14 bond columns permuted into this library's 15-column "
            "order (chemprop_bond_column_per_library_column) and a zero column inserted for "
            "'other bond type', which Chemprop does not have. The 72 atom columns, "
            "message_projection (W_h) and output_projection (W_o) are copied as they are. "
            "Fed this library's features the encoder reproduces Chemprop's CheMeleon "
            "embeddings; fed Chemprop's features it does not. Aggregation is not stored in "
            "the source file; it is the mean, as in the paper and the reference code."
        ),
    )
    return write_checkpoint(encoder, directory, provenance=provenance)


def load_chemeleon_encoder(
    *,
    config: DirectedMessagePassingConfig | None = None,
    checkpoint: ChemeleonCheckpoint | None = None,
) -> DirectedMessagePassingEncoder:
    """An encoder carrying the pretrained weights: molecules in, 2048-wide embeddings out.

    The weights are the ones shipped with the library unless ``checkpoint`` names a published
    ``chemeleon_mp.pt`` to translate instead. ``config`` may change the dropout; every field
    the weights fix has to agree with them.

    Raises:
        CheckpointError: if the weights cannot be read or ``config`` disagrees with them.
    """
    weights = _chemeleon_weights(checkpoint)
    encoder = DirectedMessagePassingEncoder(_checked_config(config, weights))
    encoder.load_state_dict(weights.encoder_state, strict=True)
    return encoder


def load_chemeleon_network(
    output_size: int,
    *,
    config: DirectedMessagePassingConfig | None = None,
    checkpoint: ChemeleonCheckpoint | None = None,
) -> DirectedMessagePassingNetwork:
    """A network for fine-tuning: the pretrained encoder under a freshly initialised head.

    The weights are the ones shipped with the library unless ``checkpoint`` names a published
    ``chemeleon_mp.pt`` to translate instead. ``config`` may change the dropout and the head;
    every encoder field the weights fix has to agree with them. Every parameter is trainable.

    Raises:
        CheckpointError: if the weights cannot be read or ``config`` disagrees with them.
    """
    weights = _chemeleon_weights(checkpoint)
    network = DirectedMessagePassingNetwork(
        _checked_config(config, weights), output_size
    )
    network.encoder.load_state_dict(weights.encoder_state, strict=True)
    return network


def _chemeleon_weights(
    checkpoint: ChemeleonCheckpoint | None,
) -> ImportedEncoderWeights:
    if checkpoint is None:
        return read_shipped_chemeleon_weights()
    return read_chemeleon_checkpoint(checkpoint)


def _verify_digest(checkpoint: ChemeleonCheckpoint) -> str:
    if not checkpoint.path.is_file():
        raise ChemeleonCheckpointError(f"no checkpoint file at {checkpoint.path}")
    try:
        digest = file_sha256(checkpoint.path)
    except CheckpointError as error:
        raise ChemeleonCheckpointError(str(error)) from error
    if checkpoint.sha256 is not None and digest != checkpoint.sha256.lower():
        raise ChemeleonCheckpointError(
            f"{checkpoint.path} has SHA-256 {digest}, expected {checkpoint.sha256}; "
            "the file is truncated, altered, or a different version of the weights"
        )
    return digest


def _config_from_hyperparameters(
    hyperparameters: ChempropMessagePassingHyperparameters,
) -> DirectedMessagePassingConfig:
    chemprop_bond_feature_length = sum(
        column is not None for column in chemprop_bond_column_per_library_column()
    )
    problems: list[str] = []
    if hyperparameters.atom_feature_length != ATOM_FEATURE_LENGTH:
        problems.append(
            f"atom feature width {hyperparameters.atom_feature_length}, this library "
            f"produces {ATOM_FEATURE_LENGTH}"
        )
    if hyperparameters.bond_feature_length != chemprop_bond_feature_length:
        problems.append(
            f"bond feature width {hyperparameters.bond_feature_length}, the Chemprop layout "
            f"this library can translate has {chemprop_bond_feature_length}"
        )
    if hyperparameters.activation.lower() != "relu":
        problems.append(
            f"activation {hyperparameters.activation!r}, only ReLU is mapped"
        )
    if hyperparameters.undirected:
        problems.append(
            "undirected message passing, which this library does not implement"
        )
    if hyperparameters.atom_descriptor_length is not None:
        problems.append("extra atom descriptors, which this library does not implement")
    if problems:
        raise ChemeleonCheckpointError(
            "the checkpoint does not describe an encoder this library implements: "
            + "; ".join(problems)
        )
    return DirectedMessagePassingConfig(
        hidden_size=hyperparameters.hidden_size,
        message_passing_steps=hyperparameters.depth,
        dropout=hyperparameters.dropout,
        activation_negative_slope=0.0,
        aggregation="mean",
        bias=hyperparameters.bias,
    )


def _translate_state(
    chemprop_state: object,
    hyperparameters: ChempropMessagePassingHyperparameters,
    config: DirectedMessagePassingConfig,
) -> dict[str, torch.Tensor]:
    expected_shapes = {
        name: tuple(parameter.shape)
        for name, parameter in DirectedMessagePassingEncoder(config)
        .state_dict()
        .items()
    }
    expected_shapes["input_projection.weight"] = (
        hyperparameters.hidden_size,
        hyperparameters.atom_feature_length + hyperparameters.bond_feature_length,
    )
    expected_chemprop_names = {
        _CHEMPROP_STATE_NAME_PER_LIBRARY_STATE_NAME[name] for name in expected_shapes
    }
    if (
        not isinstance(chemprop_state, dict)
        or set(chemprop_state) != expected_chemprop_names
    ):
        found = (
            sorted(map(str, chemprop_state))
            if isinstance(chemprop_state, dict)
            else type(chemprop_state).__name__
        )
        raise ChemeleonCheckpointError(
            f"the state dictionary should hold exactly {sorted(expected_chemprop_names)}, "
            f"found {found}"
        )

    encoder_state: dict[str, torch.Tensor] = {}
    for library_name, expected_shape in expected_shapes.items():
        chemprop_name = _CHEMPROP_STATE_NAME_PER_LIBRARY_STATE_NAME[library_name]
        tensor = chemprop_state[chemprop_name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != expected_shape
        ):
            found = (
                tuple(tensor.shape)
                if isinstance(tensor, torch.Tensor)
                else type(tensor).__name__
            )
            raise ChemeleonCheckpointError(
                f"{chemprop_name} should have shape {expected_shape}, found {found}"
            )
        if not torch.isfinite(tensor).all():
            raise ChemeleonCheckpointError(f"{chemprop_name} holds non-finite values")
        encoder_state[library_name] = tensor.detach().clone()

    encoder_state["input_projection.weight"] = _input_projection_in_library_columns(
        encoder_state["input_projection.weight"]
    )
    return encoder_state


def _input_projection_in_library_columns(chemprop_weight: torch.Tensor) -> torch.Tensor:
    """Reorder the bond columns of ``W_i`` and add the zero "other bond type" column."""
    library_weight = chemprop_weight.new_zeros(
        (chemprop_weight.shape[0], ATOM_FEATURE_LENGTH + BOND_FEATURE_LENGTH)
    )
    library_weight[:, :ATOM_FEATURE_LENGTH] = chemprop_weight[:, :ATOM_FEATURE_LENGTH]
    for library_column, chemprop_column in enumerate(
        chemprop_bond_column_per_library_column()
    ):
        if chemprop_column is not None:
            library_weight[:, ATOM_FEATURE_LENGTH + library_column] = chemprop_weight[
                :, ATOM_FEATURE_LENGTH + chemprop_column
            ]
    return library_weight


def _checked_config(
    config: DirectedMessagePassingConfig | None, weights: ImportedEncoderWeights
) -> DirectedMessagePassingConfig:
    if config is None:
        return weights.config
    disagreements = [
        f"{field}={getattr(config, field)!r} (the weights need {getattr(weights.config, field)!r})"
        for field in _ENCODER_FIELDS_FIXED_BY_WEIGHTS
        if getattr(config, field) != getattr(weights.config, field)
    ]
    if disagreements:
        raise ChemeleonCheckpointError(
            "the config disagrees with the pretrained encoder: "
            + "; ".join(disagreements)
        )
    return config
