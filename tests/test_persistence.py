"""Checkpoints: a module written to safetensors and YAML comes back the same, or is refused."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file

from molecular_mpnn import (
    ATOM_FEATURE_LENGTH,
    BOND_FEATURE_LENGTH,
    CheckpointError,
    DirectedMessagePassingConfig,
    DirectedMessagePassingEncoder,
    DirectedMessagePassingNetwork,
    EncoderContents,
    NetworkContents,
    UnrecordedProvenance,
    batch_molecular_graphs,
    molecular_graph_from_smiles,
    read_checkpoint,
    read_checkpoint_manifest,
    read_checkpoint_weights,
    write_checkpoint,
)
from molecular_mpnn.persistence import (
    CHECKPOINT_FORMAT_VERSION,
    CONFIG_FILE_NAME,
    WEIGHTS_FILE_NAME,
    file_sha256,
)

SMALL_CONFIG = DirectedMessagePassingConfig(
    hidden_size=8,
    message_passing_steps=2,
    aggregation="mean",
    dropout=0.1,
    feed_forward_hidden_size=5,
    bias=True,
)


def _batch():
    return batch_molecular_graphs(
        [molecular_graph_from_smiles(smiles) for smiles in ["CCO", "c1ccccc1", "C"]]
    )


def _rewrite_manifest(directory: Path, change) -> None:
    config_path = directory / CONFIG_FILE_NAME
    content = yaml.safe_load(config_path.read_text())
    change(content)
    config_path.write_text(yaml.safe_dump(content, sort_keys=False))


def _replace_weights(directory: Path, state: dict[str, torch.Tensor]) -> None:
    """Swap the weights and keep the manifest's digest in step, so only the content is wrong."""
    save_file(state, str(directory / WEIGHTS_FILE_NAME))
    digest = file_sha256(directory / WEIGHTS_FILE_NAME)

    def change(content: dict) -> None:
        content["weights"]["sha256"] = digest

    _rewrite_manifest(directory, change)


def test_network_round_trip_keeps_every_parameter_and_prediction(tmp_path):
    torch.manual_seed(0)
    network = DirectedMessagePassingNetwork(SMALL_CONFIG, output_size=3).eval()
    written = write_checkpoint(network, tmp_path / "checkpoint")

    assert written.weights_path == tmp_path / "checkpoint" / WEIGHTS_FILE_NAME
    assert written.config_path == tmp_path / "checkpoint" / CONFIG_FILE_NAME
    assert sorted(path.name for path in written.directory.iterdir()) == [
        CONFIG_FILE_NAME,
        WEIGHTS_FILE_NAME,
    ]
    assert written.manifest.format_version == CHECKPOINT_FORMAT_VERSION
    assert written.manifest.contents == NetworkContents(output_size=3)
    assert written.manifest.architecture == SMALL_CONFIG
    assert written.manifest.features.atom_feature_length == ATOM_FEATURE_LENGTH
    assert written.manifest.features.bond_feature_length == BOND_FEATURE_LENGTH
    assert written.manifest.weights.sha256 == file_sha256(written.weights_path)
    assert written.manifest.provenance == UnrecordedProvenance()

    loaded = read_checkpoint(written.directory)
    assert loaded.manifest == written.manifest
    assert isinstance(loaded.module, DirectedMessagePassingNetwork)
    assert loaded.module.output_size == 3
    assert loaded.module.config == SMALL_CONFIG
    for name, tensor in network.state_dict().items():
        assert torch.equal(loaded.module.state_dict()[name], tensor)
    with torch.no_grad():
        assert torch.equal(loaded.module.eval()(_batch()), network(_batch()))


def test_encoder_round_trip(tmp_path):
    torch.manual_seed(1)
    encoder = DirectedMessagePassingEncoder(SMALL_CONFIG).eval()
    written = write_checkpoint(encoder, tmp_path)
    assert written.manifest.contents == EncoderContents()
    assert set(load_file(str(written.weights_path))) == set(encoder.state_dict())

    loaded = read_checkpoint(tmp_path)
    assert isinstance(loaded.module, DirectedMessagePassingEncoder)
    with torch.no_grad():
        assert torch.equal(loaded.module.eval()(_batch()), encoder(_batch()))
    assert read_checkpoint_manifest(tmp_path) == written.manifest
    assert read_checkpoint_weights(tmp_path).state.keys() == encoder.state_dict().keys()


def test_manifest_is_plain_yaml_with_the_documented_keys(tmp_path):
    write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), tmp_path)
    content = yaml.safe_load((tmp_path / CONFIG_FILE_NAME).read_text())
    assert list(content) == [
        "format_version",
        "contents",
        "architecture",
        "features",
        "weights",
        "provenance",
    ]
    assert content["contents"] == {"kind": "encoder"}
    assert content["architecture"]["hidden_size"] == 8
    assert content["weights"]["file_name"] == WEIGHTS_FILE_NAME
    assert content["provenance"] == {"kind": "unrecorded"}


def test_writing_twice_gives_the_same_bytes(tmp_path):
    torch.manual_seed(2)
    encoder = DirectedMessagePassingEncoder(SMALL_CONFIG)
    first = write_checkpoint(encoder, tmp_path / "first")
    second = write_checkpoint(encoder, tmp_path / "second")
    assert first.manifest == second.manifest
    assert first.config_path.read_text() == second.config_path.read_text()


def test_missing_files_are_refused(tmp_path):
    with pytest.raises(CheckpointError, match="no checkpoint manifest"):
        read_checkpoint(tmp_path)
    write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), tmp_path)
    (tmp_path / WEIGHTS_FILE_NAME).unlink()
    with pytest.raises(CheckpointError, match="no weights file"):
        read_checkpoint(tmp_path)


def test_altered_weights_are_refused(tmp_path):
    written = write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), tmp_path)
    content = bytearray(written.weights_path.read_bytes())
    content[-1] ^= 0xFF
    written.weights_path.write_bytes(bytes(content))
    with pytest.raises(CheckpointError, match="SHA-256"):
        read_checkpoint(tmp_path)


def test_weights_file_that_is_not_safetensors_is_refused(tmp_path):
    write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), tmp_path)
    (tmp_path / WEIGHTS_FILE_NAME).write_bytes(b"not safetensors")
    digest = file_sha256(tmp_path / WEIGHTS_FILE_NAME)

    def change(content: dict) -> None:
        content["weights"]["sha256"] = digest

    _rewrite_manifest(tmp_path, change)
    with pytest.raises(CheckpointError, match="not a readable safetensors"):
        read_checkpoint(tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda content: content.update(format_version=2), "format version"),
        (lambda content: content.update(unknown_key=1), "format version"),
        (lambda content: content["contents"].update(kind="ensemble"), "format version"),
        (
            lambda content: content["architecture"].update(hidden_size=-1),
            "format version",
        ),
        (
            lambda content: content["features"].update(bond_feature_length=14),
            "14 bond features",
        ),
        (
            lambda content: content["weights"].update(
                file_name="../weights.safetensors"
            ),
            "plain file name",
        ),
        (
            lambda content: content["architecture"].update(hidden_size=16),
            "not those of the architecture",
        ),
        (
            lambda content: content.update(
                contents={"kind": "network", "output_size": 1}
            ),
            "not those of the architecture",
        ),
    ],
)
def test_manifest_that_does_not_describe_the_weights_is_refused(
    tmp_path, change, message
):
    write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), tmp_path)
    _rewrite_manifest(tmp_path, change)
    with pytest.raises(CheckpointError, match=message):
        read_checkpoint(tmp_path)


def test_manifest_that_is_not_yaml_is_refused(tmp_path):
    write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), tmp_path)
    (tmp_path / CONFIG_FILE_NAME).write_text("contents: [unclosed")
    with pytest.raises(CheckpointError, match="cannot read"):
        read_checkpoint(tmp_path)
    (tmp_path / CONFIG_FILE_NAME).write_text("- a list\n")
    with pytest.raises(CheckpointError, match="format version"):
        read_checkpoint(tmp_path)


def test_non_finite_weights_are_refused_on_both_sides(tmp_path):
    encoder = DirectedMessagePassingEncoder(SMALL_CONFIG)
    write_checkpoint(encoder, tmp_path / "good")
    state = load_file(str(tmp_path / "good" / WEIGHTS_FILE_NAME))
    state["output_projection.bias"][0] = float("nan")
    _replace_weights(tmp_path / "good", state)
    with pytest.raises(CheckpointError, match="not finite"):
        read_checkpoint(tmp_path / "good")

    with torch.no_grad():
        encoder.output_projection.bias[0] = float("inf")
    with pytest.raises(CheckpointError, match="refusing to write"):
        write_checkpoint(encoder, tmp_path / "bad")
    assert not (tmp_path / "bad" / CONFIG_FILE_NAME).exists()
    assert not (tmp_path / "bad" / WEIGHTS_FILE_NAME).exists()


def test_something_that_is_not_a_model_is_refused(tmp_path):
    with pytest.raises(CheckpointError, match="not a Linear"):
        write_checkpoint(torch.nn.Linear(2, 2), tmp_path)  # ty: ignore[invalid-argument-type]


def test_directory_that_cannot_be_written_is_reported(tmp_path):
    blocking_file = tmp_path / "occupied"
    blocking_file.write_text("a file where the directory should go")
    with pytest.raises(CheckpointError, match="could not write"):
        write_checkpoint(DirectedMessagePassingEncoder(SMALL_CONFIG), blocking_file)
