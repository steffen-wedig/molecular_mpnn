"""The CheMeleon import, checked against what the real ``chemprop`` package produced.

``tests/data/chemeleon_reference.json`` was written by
``scripts/compare_chemeleon_with_chemprop.py`` from chemprop 2.3.1: Chemprop's own atom and bond
features for a set of molecules, and a sample of its CheMeleon embeddings. The shipped
checkpoint (``molecular_mpnn/pretrained/chemeleon``) is checked against those embeddings with
nothing downloaded. Two further tests read the published ``chemeleon_mp.pt`` itself, which is
not in the repository; point ``MOLECULAR_MPNN_CHEMELEON_CHECKPOINT`` at it to run them.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from molecular_mpnn import (
    ATOM_FEATURE_LENGTH,
    BOND_FEATURE_LENGTH,
    CHEMELEON_CHECKPOINT_SHA256,
    CHEMELEON_CONFIG,
    SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY,
    CheckpointError,
    ChemeleonCheckpoint,
    ChemeleonCheckpointError,
    ChempropImportProvenance,
    DirectedMessagePassingConfig,
    DirectedMessagePassingEncoder,
    EncoderContents,
    batch_molecular_graphs,
    download_chemeleon_checkpoint,
    load_chemeleon_encoder,
    load_chemeleon_network,
    molecular_graph_from_smiles,
    read_checkpoint,
    read_checkpoint_manifest,
    read_chemeleon_checkpoint,
    read_shipped_chemeleon_weights,
    write_chemeleon_checkpoint,
)
from molecular_mpnn.chemeleon import (
    CHEMELEON_CHECKPOINT_FILE_NAME,
    CHEMELEON_CHECKPOINT_URL,
    CHEMELEON_COPYRIGHT_NOTICE,
    CHEMPROP_BOND_COLUMN_NAMES,
    LIBRARY_BOND_COLUMN_NAMES,
    chemprop_bond_column_per_library_column,
    file_sha256,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = REPOSITORY_ROOT / "tests" / "data" / "chemeleon_reference.json"
COMPARISON_SCRIPT_PATH = (
    REPOSITORY_ROOT / "scripts" / "compare_chemeleon_with_chemprop.py"
)
CHECKPOINT_ENVIRONMENT_VARIABLE = "MOLECULAR_MPNN_CHEMELEON_CHECKPOINT"

CHEMPROP_BOND_FEATURE_LENGTH = 14
SMALL_HIDDEN_SIZE = 8
SMALL_DEPTH = 4


def _load_comparison_script():
    specification = importlib.util.spec_from_file_location(
        "compare_chemeleon_with_chemprop", COMPARISON_SCRIPT_PATH
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    # Registered before execution so that pydantic can resolve the script's own annotations.
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reference():
    script = _load_comparison_script()
    return script.ChemeleonReference.model_validate_json(REFERENCE_PATH.read_text())


def _dense_rows(columns_per_row: list[list[int]], width: int) -> np.ndarray:
    dense = np.zeros((len(columns_per_row), width), dtype=np.float32)
    for row, columns in enumerate(columns_per_row):
        dense[row, columns] = 1.0
    return dense


def _chemprop_atom_features(molecule) -> np.ndarray:
    dense = _dense_rows(molecule.atom_feature_columns, ATOM_FEATURE_LENGTH)
    dense[:, ATOM_FEATURE_LENGTH - 1] = molecule.atom_mass_features
    return dense


def _chemprop_bond_features(molecule) -> np.ndarray:
    return _dense_rows(molecule.bond_feature_columns, CHEMPROP_BOND_FEATURE_LENGTH)


def _small_chemprop_content(**hyperparameter_overrides) -> dict:
    """A checkpoint in Chemprop's format, small enough to build in a test."""
    generator = torch.Generator().manual_seed(0)
    input_width = ATOM_FEATURE_LENGTH + CHEMPROP_BOND_FEATURE_LENGTH
    hyperparameters = {
        "d_v": ATOM_FEATURE_LENGTH,
        "d_e": CHEMPROP_BOND_FEATURE_LENGTH,
        "d_h": SMALL_HIDDEN_SIZE,
        "bias": False,
        "depth": SMALL_DEPTH,
        "dropout": 0.0,
        "activation": "relu",
        "undirected": False,
        "d_vd": None,
        "V_d_transform": None,
        "graph_transform": None,
    }
    hyperparameters.update(hyperparameter_overrides)
    return {
        "hyper_parameters": hyperparameters,
        "state_dict": {
            "W_i.weight": torch.randn(
                (SMALL_HIDDEN_SIZE, input_width), generator=generator
            ),
            "W_h.weight": torch.randn(
                (SMALL_HIDDEN_SIZE, SMALL_HIDDEN_SIZE), generator=generator
            ),
            "W_o.weight": torch.randn(
                (SMALL_HIDDEN_SIZE, ATOM_FEATURE_LENGTH + SMALL_HIDDEN_SIZE),
                generator=generator,
            ),
            "W_o.bias": torch.randn((SMALL_HIDDEN_SIZE,), generator=generator),
        },
    }


def _write_checkpoint(directory: Path, content: object) -> ChemeleonCheckpoint:
    path = directory / CHEMELEON_CHECKPOINT_FILE_NAME
    torch.save(content, path)
    return ChemeleonCheckpoint(path=path, sha256=None)


def _chemprop_reference_embedding(content: dict, molecule) -> torch.Tensor:
    """Chemprop's ``BondMessagePassing`` and mean aggregation, written out on its own features.

    This follows ``chemprop/nn/message_passing/base.py`` line for line and shares no code with
    the library's encoder, so the two can only agree if the import translated the columns.
    """
    state = {name: tensor.double() for name, tensor in content["state_dict"].items()}
    atom_features = torch.from_numpy(_chemprop_atom_features(molecule)).double()
    bond_features = torch.from_numpy(_chemprop_bond_features(molecule)).double()
    source_atoms = torch.tensor(molecule.edge_source_atoms, dtype=torch.int64)
    target_atoms = torch.tensor(molecule.edge_target_atoms, dtype=torch.int64)
    reverse_edges = torch.arange(len(source_atoms)) ^ 1
    atom_count = atom_features.shape[0]

    def sum_into_atoms(edge_states: torch.Tensor) -> torch.Tensor:
        summed = torch.zeros((atom_count, edge_states.shape[1]), dtype=torch.float64)
        return summed.index_add(0, target_atoms, edge_states)

    initial_states = (
        torch.cat([atom_features[source_atoms], bond_features], dim=1)
        @ state["W_i.weight"].T
    )
    edge_states = torch.relu(initial_states)
    for _ in range(1, content["hyper_parameters"]["depth"]):
        messages = (
            sum_into_atoms(edge_states)[source_atoms] - edge_states[reverse_edges]
        )
        edge_states = torch.relu(initial_states + messages @ state["W_h.weight"].T)
    atom_states = torch.relu(
        torch.cat([atom_features, sum_into_atoms(edge_states)], dim=1)
        @ state["W_o.weight"].T
        + state["W_o.bias"]
    )
    return atom_states.mean(dim=0)


def test_published_config_is_what_the_paper_describes():
    assert CHEMELEON_CONFIG.hidden_size == 2048
    assert CHEMELEON_CONFIG.message_passing_steps == 6
    assert CHEMELEON_CONFIG.aggregation == "mean"
    assert CHEMELEON_CONFIG.bias is False
    assert CHEMELEON_CONFIG.dropout == 0.0
    assert CHEMELEON_CONFIG.activation_negative_slope == 0.0


def test_bond_column_map_moves_conjugated_and_ring_behind_stereo():
    assert chemprop_bond_column_per_library_column() == (
        0,  # null bond
        1,  # single
        2,  # double
        3,  # triple
        4,  # aromatic
        None,  # other bond type, which Chemprop does not have
        7,  # six stereo choices and their "other" slot
        8,
        9,
        10,
        11,
        12,
        13,
        5,  # conjugated
        6,  # ring
    )


def test_reference_covers_the_rare_feature_slots(reference):
    stereo_columns = {
        column
        for molecule in reference.molecules
        for columns in molecule.bond_feature_columns
        for column in columns
        if column >= 7
    }
    assert len(stereo_columns) >= 3  # none, Z and E
    assert any(
        # A bond whose type Chemprop does not list carries no bond type bit at all.
        not {1, 2, 3, 4} & set(columns)
        for molecule in reference.molecules
        for columns in molecule.bond_feature_columns
    )
    assert any(not molecule.bond_feature_columns for molecule in reference.molecules)


def test_atom_features_equal_chemprop_column_for_column(reference):
    for molecule in reference.molecules:
        graph = molecular_graph_from_smiles(molecule.smiles)
        np.testing.assert_allclose(
            graph.atom_features,
            _chemprop_atom_features(molecule),
            rtol=0.0,
            atol=1e-6,
            err_msg=molecule.smiles,
        )


def test_bond_features_equal_chemprop_after_the_column_map(reference):
    column_map = chemprop_bond_column_per_library_column()
    for molecule in reference.molecules:
        graph = molecular_graph_from_smiles(molecule.smiles)
        chemprop_features = _chemprop_bond_features(molecule)
        assert graph.edge_features.shape == (
            len(molecule.bond_feature_columns),
            BOND_FEATURE_LENGTH,
        )
        for library_column, chemprop_column in enumerate(column_map):
            if chemprop_column is None:
                continue
            np.testing.assert_array_equal(
                graph.edge_features[:, library_column],
                chemprop_features[:, chemprop_column],
                err_msg=f"{molecule.smiles}, library bond column {library_column}",
            )
        np.testing.assert_array_equal(
            graph.edge_source_atoms, molecule.edge_source_atoms
        )
        np.testing.assert_array_equal(
            graph.edge_target_atoms, molecule.edge_target_atoms
        )


def test_translated_weights_keep_every_chemprop_column(tmp_path):
    content = _small_chemprop_content()
    weights = read_chemeleon_checkpoint(_write_checkpoint(tmp_path, content))
    chemprop_weight = content["state_dict"]["W_i.weight"]
    library_weight = weights.encoder_state["input_projection.weight"]

    assert library_weight.shape == (
        SMALL_HIDDEN_SIZE,
        ATOM_FEATURE_LENGTH + BOND_FEATURE_LENGTH,
    )
    assert torch.equal(
        library_weight[:, :ATOM_FEATURE_LENGTH],
        chemprop_weight[:, :ATOM_FEATURE_LENGTH],
    )
    for library_column, chemprop_column in enumerate(
        chemprop_bond_column_per_library_column()
    ):
        translated = library_weight[:, ATOM_FEATURE_LENGTH + library_column]
        if chemprop_column is None:
            assert torch.count_nonzero(translated) == 0
        else:
            assert torch.equal(
                translated, chemprop_weight[:, ATOM_FEATURE_LENGTH + chemprop_column]
            )
    assert torch.equal(
        weights.encoder_state["message_projection.weight"],
        content["state_dict"]["W_h.weight"],
    )
    assert torch.equal(
        weights.encoder_state["output_projection.weight"],
        content["state_dict"]["W_o.weight"],
    )
    assert torch.equal(
        weights.encoder_state["output_projection.bias"],
        content["state_dict"]["W_o.bias"],
    )
    assert weights.config == DirectedMessagePassingConfig(
        hidden_size=SMALL_HIDDEN_SIZE,
        message_passing_steps=SMALL_DEPTH,
        aggregation="mean",
    )
    assert weights.sha256 == file_sha256(tmp_path / CHEMELEON_CHECKPOINT_FILE_NAME)


def test_imported_encoder_reproduces_chemprop_arithmetic_on_chemprop_features(
    tmp_path, reference
):
    content = _small_chemprop_content()
    encoder = load_chemeleon_encoder(
        checkpoint=_write_checkpoint(tmp_path, content)
    ).double()
    for molecule in reference.molecules:
        graph = molecular_graph_from_smiles(molecule.smiles)
        batch = batch_molecular_graphs([graph])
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
            embedding = encoder(batch)[0]
        expected = _chemprop_reference_embedding(content, molecule)
        assert torch.allclose(embedding, expected, rtol=0.0, atol=1e-9), molecule.smiles


def test_network_takes_the_pretrained_encoder_and_a_fresh_head(tmp_path):
    content = _small_chemprop_content()
    checkpoint = _write_checkpoint(tmp_path, content)
    config = DirectedMessagePassingConfig(
        hidden_size=SMALL_HIDDEN_SIZE,
        message_passing_steps=SMALL_DEPTH,
        aggregation="mean",
        dropout=0.2,
        feed_forward_hidden_size=16,
    )
    network = load_chemeleon_network(
        output_size=3, config=config, checkpoint=checkpoint
    )

    assert network.config == config
    assert torch.equal(
        network.encoder.message_projection.weight, content["state_dict"]["W_h.weight"]
    )
    predictions = network.eval()(
        batch_molecular_graphs([molecular_graph_from_smiles("CCO")])
    )
    assert predictions.shape == (1, 3)
    assert all(parameter.requires_grad for parameter in network.parameters())


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden_size": SMALL_HIDDEN_SIZE * 2},
        {"message_passing_steps": SMALL_DEPTH - 1},
        {"aggregation": "norm"},
        {"bias": True},
        {"activation_negative_slope": 0.1},
    ],
)
def test_config_that_disagrees_with_the_weights_is_refused(tmp_path, overrides):
    checkpoint = _write_checkpoint(tmp_path, _small_chemprop_content())
    settings = {
        "hidden_size": SMALL_HIDDEN_SIZE,
        "message_passing_steps": SMALL_DEPTH,
        "aggregation": "mean",
    }
    settings.update(overrides)
    config = DirectedMessagePassingConfig(**settings)
    with pytest.raises(ChemeleonCheckpointError, match="disagrees"):
        load_chemeleon_network(output_size=1, config=config, checkpoint=checkpoint)
    with pytest.raises(ChemeleonCheckpointError, match="disagrees"):
        load_chemeleon_encoder(config=config, checkpoint=checkpoint)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"d_v": ATOM_FEATURE_LENGTH + 1}, "atom feature width"),
        ({"d_e": CHEMPROP_BOND_FEATURE_LENGTH + 1}, "bond feature width"),
        ({"activation": "elu"}, "activation"),
        ({"undirected": True}, "undirected"),
        ({"d_vd": 4}, "atom descriptors"),
        ({"graph_transform": "anything"}, "cannot represent"),
        ({"unknown_argument": 1}, "cannot represent"),
    ],
)
def test_unsupported_hyperparameters_are_refused(tmp_path, overrides, message):
    checkpoint = _write_checkpoint(tmp_path, _small_chemprop_content(**overrides))
    with pytest.raises(ChemeleonCheckpointError, match=message):
        read_chemeleon_checkpoint(checkpoint)


def test_wrong_tensor_shape_is_refused(tmp_path):
    content = _small_chemprop_content()
    content["state_dict"]["W_h.weight"] = torch.zeros((SMALL_HIDDEN_SIZE, 3))
    with pytest.raises(
        ChemeleonCheckpointError, match=r"W_h\.weight should have shape"
    ):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, content))


def test_library_layout_input_projection_is_not_mistaken_for_chemprop(tmp_path):
    content = _small_chemprop_content()
    content["state_dict"]["W_i.weight"] = torch.zeros(
        (SMALL_HIDDEN_SIZE, ATOM_FEATURE_LENGTH + BOND_FEATURE_LENGTH)
    )
    with pytest.raises(
        ChemeleonCheckpointError, match=r"W_i\.weight should have shape"
    ):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, content))


def test_missing_and_unexpected_tensors_are_refused(tmp_path):
    content = _small_chemprop_content()
    del content["state_dict"]["W_o.bias"]
    with pytest.raises(ChemeleonCheckpointError, match="state dictionary"):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, content))

    content = _small_chemprop_content()
    content["state_dict"]["W_d.weight"] = torch.zeros((2, 2))
    with pytest.raises(ChemeleonCheckpointError, match="state dictionary"):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, content))


def test_non_finite_weights_are_refused(tmp_path):
    content = _small_chemprop_content()
    content["state_dict"]["W_o.bias"][0] = float("nan")
    with pytest.raises(ChemeleonCheckpointError, match="non-finite"):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, content))


def test_file_with_other_content_is_refused(tmp_path):
    with pytest.raises(ChemeleonCheckpointError, match="should hold exactly"):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, {"weights": 1}))
    with pytest.raises(ChemeleonCheckpointError, match="should hold exactly"):
        read_chemeleon_checkpoint(_write_checkpoint(tmp_path, [1, 2, 3]))


def test_file_that_is_not_a_checkpoint_is_refused(tmp_path):
    path = tmp_path / CHEMELEON_CHECKPOINT_FILE_NAME
    path.write_bytes(b"this is not a torch checkpoint")
    with pytest.raises(ChemeleonCheckpointError, match="not a readable"):
        read_chemeleon_checkpoint(ChemeleonCheckpoint(path=path, sha256=None))


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(ChemeleonCheckpointError, match="no checkpoint file"):
        read_chemeleon_checkpoint(ChemeleonCheckpoint(path=tmp_path / "absent.pt"))


def test_digest_is_checked_against_the_published_one_by_default(tmp_path):
    checkpoint = _write_checkpoint(tmp_path, _small_chemprop_content())
    published = ChemeleonCheckpoint(path=checkpoint.path)
    assert published.sha256 == CHEMELEON_CHECKPOINT_SHA256
    with pytest.raises(ChemeleonCheckpointError, match="SHA-256"):
        read_chemeleon_checkpoint(published)

    matching = ChemeleonCheckpoint(
        path=checkpoint.path, sha256=file_sha256(checkpoint.path).upper()
    )
    assert read_chemeleon_checkpoint(matching).sha256 == file_sha256(checkpoint.path)


def test_download_verifies_and_reuses_the_file(tmp_path):
    source_directory = tmp_path / "source"
    source_directory.mkdir()
    source = _write_checkpoint(source_directory, _small_chemprop_content())
    digest = file_sha256(source.path)
    target_directory = tmp_path / "target"

    downloaded = download_chemeleon_checkpoint(
        target_directory, url=source.path.as_uri(), sha256=digest
    )
    assert downloaded.path == target_directory / CHEMELEON_CHECKPOINT_FILE_NAME
    assert file_sha256(downloaded.path) == digest
    assert [entry.name for entry in target_directory.iterdir()] == [
        CHEMELEON_CHECKPOINT_FILE_NAME
    ]

    # The file is there now, so an unreachable address is never contacted.
    reused = download_chemeleon_checkpoint(
        target_directory, url=(tmp_path / "absent.pt").as_uri(), sha256=digest
    )
    assert reused == downloaded


def test_download_with_the_wrong_digest_leaves_nothing_behind(tmp_path):
    source_directory = tmp_path / "source"
    source_directory.mkdir()
    source = _write_checkpoint(source_directory, _small_chemprop_content())
    target_directory = tmp_path / "target"

    with pytest.raises(ChemeleonCheckpointError, match="SHA-256"):
        download_chemeleon_checkpoint(target_directory, url=source.path.as_uri())
    assert list(target_directory.iterdir()) == []


def test_download_from_an_unreachable_address_is_reported(tmp_path):
    with pytest.raises(ChemeleonCheckpointError, match="could not download"):
        download_chemeleon_checkpoint(
            tmp_path / "target", url=(tmp_path / "absent.pt").as_uri()
        )


@pytest.mark.skipif(
    CHECKPOINT_ENVIRONMENT_VARIABLE not in os.environ,
    reason=f"set {CHECKPOINT_ENVIRONMENT_VARIABLE} to the downloaded chemeleon_mp.pt",
)
def test_published_weights_reproduce_the_chemprop_embeddings(reference):
    checkpoint = ChemeleonCheckpoint(
        path=Path(os.environ[CHECKPOINT_ENVIRONMENT_VARIABLE])
    )
    weights = read_chemeleon_checkpoint(checkpoint)
    assert weights.config == CHEMELEON_CONFIG
    assert weights.sha256 == reference.checkpoint_sha256

    encoder = load_chemeleon_encoder(checkpoint=checkpoint).eval()
    # The paper's 8.7 million, plus the 2048 zeros of the added "other bond type" column.
    assert sum(parameter.numel() for parameter in encoder.parameters()) == (
        8_714_240 + CHEMELEON_CONFIG.hidden_size
    )

    batch = batch_molecular_graphs(
        [
            molecular_graph_from_smiles(molecule.smiles)
            for molecule in reference.molecules
        ]
    )
    with torch.no_grad():
        embeddings = encoder(batch)
    assert embeddings.shape == (len(reference.molecules), CHEMELEON_CONFIG.hidden_size)

    largest_difference = 0.0
    for molecule, embedding in zip(reference.molecules, embeddings, strict=True):
        sample = embedding[:: reference.embedding_sample_stride].double()
        expected = torch.tensor(molecule.embedding_sample, dtype=torch.float64)
        largest_difference = max(
            largest_difference, float((sample - expected).abs().max())
        )
        assert float(embedding.double().mean()) == pytest.approx(
            molecule.embedding_mean, abs=1e-6
        )
        assert float(embedding.double().norm()) == pytest.approx(
            molecule.embedding_norm, abs=1e-5
        )
    # Single precision against Chemprop's double precision: rounding only. Leaving the bond
    # columns untranslated moves these embeddings by 0.3 to 1.3.
    assert largest_difference < 5e-6


def _double_precision_batch(smiles: list[str]):
    batch = batch_molecular_graphs([molecular_graph_from_smiles(one) for one in smiles])
    return type(batch)(
        atom_features=batch.atom_features.double(),
        edge_features=batch.edge_features.double(),
        edge_source_atoms=batch.edge_source_atoms,
        edge_target_atoms=batch.edge_target_atoms,
        reverse_edge_index=batch.reverse_edge_index,
        molecule_index_per_atom=batch.molecule_index_per_atom,
        molecule_count=batch.molecule_count,
    )


def _largest_difference_from_reference(embeddings: torch.Tensor, reference) -> float:
    largest_difference = 0.0
    for molecule, embedding in zip(reference.molecules, embeddings, strict=True):
        sample = embedding[:: reference.embedding_sample_stride].double()
        expected = torch.tensor(molecule.embedding_sample, dtype=torch.float64)
        largest_difference = max(
            largest_difference, float((sample - expected).abs().max())
        )
    return largest_difference


def test_bond_column_names_agree_with_the_column_map():
    column_map = chemprop_bond_column_per_library_column()
    assert len(LIBRARY_BOND_COLUMN_NAMES) == BOND_FEATURE_LENGTH
    assert len(CHEMPROP_BOND_COLUMN_NAMES) == CHEMPROP_BOND_FEATURE_LENGTH
    for library_name, chemprop_column in zip(
        LIBRARY_BOND_COLUMN_NAMES, column_map, strict=True
    ):
        if chemprop_column is None:
            assert library_name == "other bond type"
        else:
            assert library_name == CHEMPROP_BOND_COLUMN_NAMES[chemprop_column]


def test_shipped_checkpoint_records_where_it_came_from():
    manifest = read_checkpoint_manifest(SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY)
    assert manifest.contents == EncoderContents()
    assert manifest.architecture == CHEMELEON_CONFIG
    assert manifest.features.atom_feature_length == ATOM_FEATURE_LENGTH
    assert manifest.features.bond_feature_length == BOND_FEATURE_LENGTH
    assert manifest.weights.sha256 == file_sha256(
        SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY / manifest.weights.file_name
    )

    provenance = manifest.provenance
    assert isinstance(provenance, ChempropImportProvenance)
    assert provenance.source_url == CHEMELEON_CHECKPOINT_URL
    assert provenance.source_sha256 == CHEMELEON_CHECKPOINT_SHA256
    assert provenance.license == "MIT"
    assert provenance.copyright_notice == CHEMELEON_COPYRIGHT_NOTICE
    assert "Burns" in provenance.citation and "10692" in provenance.citation
    assert provenance.bond_columns_permuted_into_library_order is True
    assert tuple(provenance.chemprop_bond_column_per_library_column) == (
        chemprop_bond_column_per_library_column()
    )
    assert tuple(provenance.library_bond_column_names) == LIBRARY_BOND_COLUMN_NAMES
    assert tuple(provenance.chemprop_bond_column_names) == CHEMPROP_BOND_COLUMN_NAMES
    assert "permuted" in provenance.note

    license_text = (
        SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY / provenance.license_file_name
    ).read_text()
    assert license_text.startswith("MIT License")
    assert CHEMELEON_COPYRIGHT_NOTICE in license_text


def test_shipped_weights_are_the_published_encoder(reference):
    weights = read_shipped_chemeleon_weights()
    assert weights.config == CHEMELEON_CONFIG
    assert weights.sha256 == CHEMELEON_CHECKPOINT_SHA256 == reference.checkpoint_sha256
    assert all(
        tensor.dtype == torch.float32 for tensor in weights.encoder_state.values()
    )
    other_bond_type_column = ATOM_FEATURE_LENGTH + LIBRARY_BOND_COLUMN_NAMES.index(
        "other bond type"
    )
    input_projection = weights.encoder_state["input_projection.weight"]
    assert torch.count_nonzero(input_projection[:, other_bond_type_column]) == 0
    # The paper's 8.7 million, plus the 2048 zeros of the added "other bond type" column.
    assert sum(tensor.numel() for tensor in weights.encoder_state.values()) == (
        8_714_240 + CHEMELEON_CONFIG.hidden_size
    )

    loaded = read_checkpoint(SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY)
    assert isinstance(loaded.module, DirectedMessagePassingEncoder)


def test_shipped_checkpoint_reproduces_the_chemprop_embeddings(reference):
    """No download and no environment variable: the default route to CheMeleon."""
    smiles = [molecule.smiles for molecule in reference.molecules]
    encoder = load_chemeleon_encoder().eval()

    with torch.no_grad():
        embeddings = encoder(
            batch_molecular_graphs([molecular_graph_from_smiles(one) for one in smiles])
        )
    assert embeddings.shape == (len(smiles), CHEMELEON_CONFIG.hidden_size)
    # Single precision against Chemprop's double precision: rounding only.
    assert _largest_difference_from_reference(embeddings, reference) < 1e-6
    for molecule, embedding in zip(reference.molecules, embeddings, strict=True):
        assert float(embedding.double().mean()) == pytest.approx(
            molecule.embedding_mean, abs=1e-6
        )
        assert float(embedding.double().norm()) == pytest.approx(
            molecule.embedding_norm, abs=1e-5
        )

    # The reference holds Chemprop's double precision embeddings. The float32 weights, cast
    # to double and run in double, reproduce them to the last few bits.
    with torch.no_grad():
        double_embeddings = encoder.double()(_double_precision_batch(smiles))
    assert _largest_difference_from_reference(double_embeddings, reference) < 1e-14


def test_shipped_weights_fed_chemprop_column_order_do_not_reproduce_chemprop(reference):
    """The negative control: the permutation is doing something and is stored applied.

    Undoing it (the shipped input projection put back into Chemprop's column order, which is
    what the published ``W_i`` padded with a zero column looks like) moves the embedding of
    every molecule that has a bond by far more than rounding.
    """
    weights = read_shipped_chemeleon_weights()
    shipped_projection = weights.encoder_state["input_projection.weight"]
    chemprop_order_projection = torch.zeros_like(shipped_projection)
    chemprop_order_projection[:, :ATOM_FEATURE_LENGTH] = shipped_projection[
        :, :ATOM_FEATURE_LENGTH
    ]
    for library_column, chemprop_column in enumerate(
        chemprop_bond_column_per_library_column()
    ):
        if chemprop_column is not None:
            chemprop_order_projection[:, ATOM_FEATURE_LENGTH + chemprop_column] = (
                shipped_projection[:, ATOM_FEATURE_LENGTH + library_column]
            )
    assert not torch.equal(chemprop_order_projection, shipped_projection)
    state = dict(weights.encoder_state)
    state["input_projection.weight"] = chemprop_order_projection
    encoder = DirectedMessagePassingEncoder(weights.config)
    encoder.load_state_dict(state, strict=True)
    encoder.eval()

    molecules_with_a_bond = 0
    for molecule in reference.molecules:
        with torch.no_grad():
            embedding = encoder(
                batch_molecular_graphs([molecular_graph_from_smiles(molecule.smiles)])
            )[0]
        sample = embedding[:: reference.embedding_sample_stride].double()
        expected = torch.tensor(molecule.embedding_sample, dtype=torch.float64)
        difference = float((sample - expected).abs().max())
        if molecule.bond_feature_columns:
            molecules_with_a_bond += 1
            assert difference > 0.05, molecule.smiles
        else:
            assert difference < 1e-6, molecule.smiles
    assert molecules_with_a_bond >= 20


def test_shipped_network_has_the_pretrained_encoder_and_a_fresh_trainable_head():
    config = CHEMELEON_CONFIG.model_copy(update={"feed_forward_hidden_size": 256})
    network = load_chemeleon_network(output_size=2, config=config)
    weights = read_shipped_chemeleon_weights()
    for name, tensor in weights.encoder_state.items():
        assert torch.equal(network.encoder.state_dict()[name], tensor)
    assert network.head[1].out_features == 256
    assert all(parameter.requires_grad for parameter in network.parameters())
    predictions = network.eval()(
        batch_molecular_graphs([molecular_graph_from_smiles("CCO")])
    )
    assert predictions.shape == (1, 2)

    with pytest.raises(ChemeleonCheckpointError, match="disagrees"):
        load_chemeleon_network(
            output_size=1, config=DirectedMessagePassingConfig(hidden_size=2048)
        )


def test_conversion_writes_the_translated_weights_and_their_provenance(tmp_path):
    source_directory = tmp_path / "source"
    source_directory.mkdir()
    content = _small_chemprop_content()
    source = _write_checkpoint(source_directory, content)
    translated = read_chemeleon_checkpoint(source)

    written = write_chemeleon_checkpoint(source, tmp_path / "converted")
    loaded = read_checkpoint(written.directory)

    assert isinstance(loaded.module, DirectedMessagePassingEncoder)
    assert loaded.manifest == written.manifest
    assert loaded.manifest.architecture == translated.config
    provenance = loaded.manifest.provenance
    assert isinstance(provenance, ChempropImportProvenance)
    assert provenance.source_sha256 == file_sha256(source.path)
    for name, tensor in translated.encoder_state.items():
        assert torch.equal(loaded.module.state_dict()[name], tensor)

    # Converting twice gives the same bytes, so the shipped file can be regenerated and compared.
    again = write_chemeleon_checkpoint(source, tmp_path / "converted_again")
    assert again.manifest.weights.sha256 == written.manifest.weights.sha256


def test_shipped_directory_holding_another_model_is_refused(tmp_path, monkeypatch):
    source_directory = tmp_path / "source"
    source_directory.mkdir()
    source = _write_checkpoint(source_directory, _small_chemprop_content())
    write_chemeleon_checkpoint(source, tmp_path / "shipped")
    monkeypatch.setattr(
        "molecular_mpnn.chemeleon.SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY",
        tmp_path / "shipped",
    )
    with pytest.raises(ChemeleonCheckpointError, match="not the shipped CheMeleon"):
        load_chemeleon_encoder()

    monkeypatch.setattr(
        "molecular_mpnn.chemeleon.SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY",
        tmp_path / "absent",
    )
    with pytest.raises(CheckpointError, match="no checkpoint manifest"):
        load_chemeleon_encoder()


@pytest.mark.skipif(
    CHECKPOINT_ENVIRONMENT_VARIABLE not in os.environ,
    reason=f"set {CHECKPOINT_ENVIRONMENT_VARIABLE} to the downloaded chemeleon_mp.pt",
)
def test_shipped_checkpoint_is_the_conversion_of_the_published_file(tmp_path):
    checkpoint = ChemeleonCheckpoint(
        path=Path(os.environ[CHECKPOINT_ENVIRONMENT_VARIABLE])
    )
    written = write_chemeleon_checkpoint(checkpoint, tmp_path / "converted")
    shipped = read_checkpoint_manifest(SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY)
    assert written.manifest == shipped
    assert (
        written.config_path.read_text()
        == (SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY / "config.yaml").read_text()
    )
