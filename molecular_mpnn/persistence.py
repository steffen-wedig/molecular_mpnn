"""Write an encoder or a network to disk and read it back.

A checkpoint is a directory holding two files:

``weights.safetensors``
    The parameters, under the names of the module's ``state_dict``. Safetensors holds tensors
    and nothing that executes, so reading a checkpoint never unpickles anything.

``config.yaml``
    A :class:`CheckpointManifest`: what the weights are (an encoder alone, or a network with
    its head), the architecture they belong to, the feature widths they were trained on, the
    SHA-256 of the weights file, and where the weights came from.

The weights are tied to this library's feature columns. The manifest therefore records the two
feature widths and a reader refuses a checkpoint whose widths differ from the installed
featuriser's, instead of loading weights against columns that mean something else.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from molecular_mpnn.featurization import ATOM_FEATURE_LENGTH, BOND_FEATURE_LENGTH
from molecular_mpnn.model import (
    DirectedMessagePassingConfig,
    DirectedMessagePassingEncoder,
    DirectedMessagePassingNetwork,
)

WEIGHTS_FILE_NAME = "weights.safetensors"
CONFIG_FILE_NAME = "config.yaml"
CHECKPOINT_FORMAT_VERSION = 1


class CheckpointError(ValueError):
    """A checkpoint that is missing, altered, malformed, or not for this library's features."""


class EncoderContents(BaseModel):
    """The weights of a :class:`DirectedMessagePassingEncoder`: molecules to embeddings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["encoder"] = "encoder"


class NetworkContents(BaseModel):
    """The weights of a :class:`DirectedMessagePassingNetwork`: the encoder and its head."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["network"] = "network"
    output_size: int = Field(gt=0)


CheckpointContents = Annotated[
    EncoderContents | NetworkContents, Field(discriminator="kind")
]


class UnrecordedProvenance(BaseModel):
    """Weights the caller trained and wrote without saying more about them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["unrecorded"] = "unrecorded"


class ChempropImportProvenance(BaseModel):
    """Weights translated from a published Chemprop message passing block.

    The source file is named with its address and digest, so the translation can be repeated
    and compared, and with its licence, so the weights can be passed on with the notice the
    licence asks for.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["chemprop_import"] = "chemprop_import"
    name: str
    source_url: str
    source_file_name: str
    source_sha256: str
    license: str
    copyright_notice: str
    #: The file next to ``config.yaml`` that holds the full licence text.
    license_file_name: str
    citation: str
    #: Always true for a checkpoint this library wrote: the input projection is stored in
    #: this library's bond column order, not in Chemprop's.
    bond_columns_permuted_into_library_order: Literal[True] = True
    #: For every bond column of this library, the Chemprop bond column whose weights it
    #: holds; ``null`` is the column Chemprop does not have, stored as zeros.
    chemprop_bond_column_per_library_column: list[int | None]
    library_bond_column_names: list[str]
    chemprop_bond_column_names: list[str]
    note: str


CheckpointProvenance = Annotated[
    UnrecordedProvenance | ChempropImportProvenance, Field(discriminator="kind")
]


class FeatureWidths(BaseModel):
    """The widths of the atom and bond feature vectors the weights were trained on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    atom_feature_length: int = Field(gt=0)
    bond_feature_length: int = Field(gt=0)


class WeightsFile(BaseModel):
    """The weights file next to the manifest, and the digest it has to carry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    file_name: str = WEIGHTS_FILE_NAME
    sha256: str


class CheckpointManifest(BaseModel):
    """The content of ``config.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal[1] = CHECKPOINT_FORMAT_VERSION
    contents: CheckpointContents
    architecture: DirectedMessagePassingConfig
    features: FeatureWidths
    weights: WeightsFile
    provenance: CheckpointProvenance = UnrecordedProvenance()


@dataclass(frozen=True)
class WrittenCheckpoint:
    """Where a checkpoint was written and what its manifest says."""

    directory: Path
    weights_path: Path
    config_path: Path
    manifest: CheckpointManifest


@dataclass(frozen=True)
class CheckpointWeights:
    """A checkpoint's verified parameters, not yet placed in a module."""

    manifest: CheckpointManifest
    state: dict[str, torch.Tensor]


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A checkpoint read back into the module it was written from."""

    manifest: CheckpointManifest
    module: DirectedMessagePassingEncoder | DirectedMessagePassingNetwork


def file_sha256(path: Path) -> str:
    """The SHA-256 of the file at ``path``, as lower-case hexadecimal.

    Raises:
        CheckpointError: if the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise CheckpointError(f"cannot read {path}: {error}") from error
    return digest.hexdigest()


def write_checkpoint(
    module: DirectedMessagePassingEncoder | DirectedMessagePassingNetwork,
    directory: Path,
    *,
    provenance: UnrecordedProvenance | ChempropImportProvenance | None = None,
) -> WrittenCheckpoint:
    """Write ``module`` as ``weights.safetensors`` and ``config.yaml`` into ``directory``.

    The directory is created if it is missing. The weights are written first and the manifest
    last, each through a temporary file, so an interrupted write leaves no manifest that
    describes weights which are not there.

    Raises:
        CheckpointError: if ``module`` is neither an encoder nor a network, holds a value
            that is not finite, or the files cannot be written.
    """
    if isinstance(module, DirectedMessagePassingNetwork):
        contents: EncoderContents | NetworkContents = NetworkContents(
            output_size=module.output_size
        )
    elif isinstance(module, DirectedMessagePassingEncoder):
        contents = EncoderContents()
    else:
        raise CheckpointError(
            "a checkpoint holds a DirectedMessagePassingEncoder or a "
            f"DirectedMessagePassingNetwork, not a {type(module).__name__}"
        )
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in module.state_dict().items()
    }
    for name, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise CheckpointError(
                f"{name} holds values that are not finite; refusing to write it"
            )

    weights_path = directory / WEIGHTS_FILE_NAME
    config_path = directory / CONFIG_FILE_NAME
    partial_weights_path = weights_path.with_name(weights_path.name + ".partial")
    partial_config_path = config_path.with_name(config_path.name + ".partial")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        save_file(state, str(partial_weights_path))
        manifest = CheckpointManifest(
            contents=contents,
            architecture=module.config,
            features=FeatureWidths(
                atom_feature_length=ATOM_FEATURE_LENGTH,
                bond_feature_length=BOND_FEATURE_LENGTH,
            ),
            weights=WeightsFile(sha256=file_sha256(partial_weights_path)),
            provenance=provenance or UnrecordedProvenance(),
        )
        partial_config_path.write_text(
            yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False, width=100)
        )
        partial_weights_path.replace(weights_path)
        partial_config_path.replace(config_path)
    except (OSError, SafetensorError, yaml.YAMLError) as error:
        raise CheckpointError(
            f"could not write the checkpoint into {directory}: {error}"
        ) from error
    finally:
        _remove_if_present(partial_weights_path)
        _remove_if_present(partial_config_path)
    return WrittenCheckpoint(
        directory=directory,
        weights_path=weights_path,
        config_path=config_path,
        manifest=manifest,
    )


def read_checkpoint_manifest(directory: Path) -> CheckpointManifest:
    """The manifest of the checkpoint in ``directory``, without touching the weights.

    Raises:
        CheckpointError: if ``config.yaml`` is missing, is not YAML, or is not a manifest
            this version of the library understands.
    """
    config_path = directory / CONFIG_FILE_NAME
    if not config_path.is_file():
        raise CheckpointError(f"no checkpoint manifest at {config_path}")
    try:
        content = yaml.safe_load(config_path.read_text())
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise CheckpointError(f"cannot read {config_path}: {error}") from error
    try:
        return CheckpointManifest.model_validate(content)
    except ValidationError as error:
        raise CheckpointError(
            f"{config_path} is not a checkpoint manifest of format version "
            f"{CHECKPOINT_FORMAT_VERSION}: {error}"
        ) from error


def read_checkpoint_weights(directory: Path) -> CheckpointWeights:
    """The manifest and the verified parameters of the checkpoint in ``directory``.

    The weights file has to carry the digest the manifest records, the feature widths have to
    be the installed featuriser's, and the tensors have to be exactly those of the recorded
    architecture, by name and by shape.

    Raises:
        CheckpointError: if any of that fails, or a file is missing or unreadable.
    """
    manifest = read_checkpoint_manifest(directory)
    installed_features = FeatureWidths(
        atom_feature_length=ATOM_FEATURE_LENGTH, bond_feature_length=BOND_FEATURE_LENGTH
    )
    if manifest.features != installed_features:
        raise CheckpointError(
            f"the checkpoint in {directory} was written for "
            f"{manifest.features.atom_feature_length} atom and "
            f"{manifest.features.bond_feature_length} bond features, the installed "
            f"featuriser produces {ATOM_FEATURE_LENGTH} and {BOND_FEATURE_LENGTH}"
        )
    if Path(manifest.weights.file_name).name != manifest.weights.file_name:
        raise CheckpointError(
            f"the weights file name {manifest.weights.file_name!r} in {directory} "
            "must be a plain file name next to the manifest"
        )
    weights_path = directory / manifest.weights.file_name
    if not weights_path.is_file():
        raise CheckpointError(f"no weights file at {weights_path}")
    digest = file_sha256(weights_path)
    if digest != manifest.weights.sha256.lower():
        raise CheckpointError(
            f"{weights_path} has SHA-256 {digest}, its manifest records "
            f"{manifest.weights.sha256}; the file is truncated or altered"
        )
    try:
        state = load_file(str(weights_path), device="cpu")
    except (OSError, SafetensorError) as error:
        raise CheckpointError(
            f"{weights_path} is not a readable safetensors file: {error}"
        ) from error

    expected_shapes = {
        name: tuple(tensor.shape)
        for name, tensor in _empty_module(manifest).state_dict().items()
    }
    found_shapes = {name: tuple(tensor.shape) for name, tensor in state.items()}
    if found_shapes != expected_shapes:
        differing = sorted(
            name
            for name in expected_shapes.keys() | found_shapes.keys()
            if expected_shapes.get(name) != found_shapes.get(name)
        )
        raise CheckpointError(
            f"the tensors in {weights_path} are not those of the architecture its manifest "
            "records; differing (expected shape, found shape): "
            + ", ".join(
                f"{name} ({expected_shapes.get(name)}, {found_shapes.get(name)})"
                for name in differing
            )
        )
    for name, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise CheckpointError(
                f"{name} in {weights_path} holds values that are not finite"
            )
    return CheckpointWeights(manifest=manifest, state=state)


def read_checkpoint(directory: Path) -> LoadedCheckpoint:
    """The checkpoint in ``directory`` as the encoder or the network it was written from.

    The module is returned on the CPU and in training mode, as a freshly constructed one is.

    Raises:
        CheckpointError: as :func:`read_checkpoint_weights`.
    """
    weights = read_checkpoint_weights(directory)
    module = _empty_module(weights.manifest)
    module.load_state_dict(weights.state, strict=True)
    return LoadedCheckpoint(manifest=weights.manifest, module=module)


def _remove_if_present(path: Path) -> None:
    """Remove a temporary file; a location where it could never exist is not an error."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _empty_module(
    manifest: CheckpointManifest,
) -> DirectedMessagePassingEncoder | DirectedMessagePassingNetwork:
    if isinstance(manifest.contents, NetworkContents):
        return DirectedMessagePassingNetwork(
            manifest.architecture, manifest.contents.output_size
        )
    return DirectedMessagePassingEncoder(manifest.architecture)
