# dmpnn

The directed message passing neural network of Yang et al. (2019) — the Chemprop architecture —
as a small library with six dependencies: torch, RDKit, numpy, pydantic, and safetensors and
PyYAML for checkpoints.

It exists because the `chemprop` package carries thirteen core requirements, and a project that
only wants the model pays for the command-line interface (`ConfigArgParse`, `rich`), the data
splitting (`astartes[molecules]`, and with it `aimsim_core`, `mordredcommunity`, `padelpy`,
`mhfp`), the RDKit-2D feature path (`descriptastorus`), attribution (`myerson`), a trainer
(`lightning`) and a featuriser that pins RDKit to an exact version (`cuik_molmaker_pin`). That
last one is the awkward part for a project holding its own RDKit pin, because an RDKit change
moves canonical SMILES and therefore dataset identities.

This library carries the model, the featuriser, the masked losses, a checkpoint format and the
CheMeleon pretrained encoder, and nothing else. Training loops, folds and scoring belong to the
caller.

## What it is not

Not the `chemprop` package, and not a drop-in replacement for it. The arm it produces should be
named "D-MPNN (Chemprop architecture)" rather than "Chemprop", and anyone reporting numbers from
it should first check them against real chemprop on a couple of datasets — the feature set here
follows the published multi-hot featuriser but is not guaranteed bit-identical to any particular
chemprop release.

## Use

```python
import torch

from molecular_mpnn import (
    DirectedMessagePassingConfig,
    DirectedMessagePassingNetwork,
    batch_molecular_graphs,
    masked_mean_squared_error,
    molecular_graph_from_smiles,
)

batch = batch_molecular_graphs(
    [molecular_graph_from_smiles(s) for s in ["CCO", "c1ccccc1"]]
)
network = DirectedMessagePassingNetwork(DirectedMessagePassingConfig(), output_size=1)

predictions = network(batch)  # (molecules, output_size), raw values
labels = torch.tensor([[-0.3], [float("nan")]])  # NaN marks a missing label
loss = masked_mean_squared_error(predictions, labels)
```

`DirectedMessagePassingConfig` defaults to **Chemprop 2.3.1's** settings: hidden size 300, three
message passing steps, no dropout, ReLU, a two-layer head, and `norm` aggregation (sum divided
by 100). It forbids unknown fields and is frozen, so it can be hashed into a run identity.

Beware of quoting Chemprop v1's numbers by habit: v1 defaulted to `mean` aggregation and batch
size 50, 2.x to `norm` and batch 64. The difference is not cosmetic — on FreeSolv real Chemprop
scores 2.47 under its own defaults against 2.42 under v1's. Batch size is the caller's business,
not this config's; Chemprop 2.3.1 uses 64, with Adam and a Noam-like schedule (2 warm-up epochs,
1e-4 → 1e-3 → 1e-4) and a 50-epoch cap.

Classification heads emit raw values. Apply the sigmoid yourself for stored probabilities, and
feed the logits to `masked_binary_cross_entropy`, which is the numerically stable form.

## Missing labels

A label matrix is `(molecules, targets)` with `NaN` wherever a molecule carries no label for a
target. The losses average over labelled entries only, so a multitask fit over a sparse label
matrix needs no further masking. A batch with no labelled entry at all raises
`NoLabelledEntriesError` rather than returning `NaN`, which is a mistake that otherwise
surfaces as a silently untrained network.

## Checkpoints

An encoder or a network is written as a directory of two files and read back from it:

```python
from pathlib import Path

from molecular_mpnn import read_checkpoint, write_checkpoint

written = write_checkpoint(network, Path("/some/run/checkpoint"))
loaded = read_checkpoint(Path("/some/run/checkpoint"))
loaded.module  # the DirectedMessagePassingNetwork (or Encoder) that was written
loaded.manifest  # the content of config.yaml, a CheckpointManifest
```

`weights.safetensors` holds the parameters under their `state_dict` names; safetensors carries
tensors and nothing that executes, so reading a checkpoint never unpickles. `config.yaml` is the
manifest:

| key | content |
| --- | --- |
| `format_version` | `1` |
| `contents` | `kind: encoder`, or `kind: network` with its `output_size` |
| `architecture` | every field of `DirectedMessagePassingConfig` |
| `features` | `atom_feature_length` and `bond_feature_length` the weights were trained on |
| `weights` | `file_name` and the `sha256` of the weights file |
| `provenance` | `kind: unrecorded`, or `kind: chemprop_import` with the source, licence and column map |

A reader refuses (`CheckpointError`) a weights file whose digest is not the recorded one, feature
widths that are not the installed featuriser's, tensors that are not exactly those of the
recorded architecture, values that are not finite, and a manifest with an unknown key or format
version. `read_checkpoint_manifest` reads the YAML alone and `read_checkpoint_weights` returns
the verified tensors without building a module. This is persistence only: there is still no
training loop here.

## CheMeleon pretrained weights

The encoder can start from CheMeleon (Burns et al., J. Chem. Inf. Model. 2026, 66, 10692–10701),
a Chemprop message passing block pretrained on one million PubChem molecules to regress 1613
Mordred descriptors. The weights ship with this library, so nothing is downloaded:

```python
from molecular_mpnn import (
    CHEMELEON_CONFIG,
    load_chemeleon_encoder,
    load_chemeleon_network,
)

encoder = load_chemeleon_encoder().eval()  # molecules -> (molecules, 2048)
network = load_chemeleon_network(
    output_size=1
)  # pretrained encoder, fresh head, all trainable
network = load_chemeleon_network(
    output_size=1,
    config=CHEMELEON_CONFIG.model_copy(update={"feed_forward_hidden_size": 256}),
)
```

`CHEMELEON_CONFIG` is `hidden_size=2048`, `message_passing_steps=6`, `aggregation="mean"`,
`bias=False`, `dropout=0.0`, `activation_negative_slope=0.0`. The loaders refuse a config that
disagrees with the weights on any of these except dropout; the head fields are free, because the
pretraining head is not published.

### The shipped checkpoint

`molecular_mpnn/pretrained/chemeleon/` (`SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY`) installs with
the wheel and is a checkpoint in the format above, plus the licence of the weights:

| file | content |
| --- | --- |
| `weights.safetensors` | the translated encoder, float32, 34,865,536 bytes, SHA-256 `625f46da…b57f99ad` (in full in `config.yaml`) |
| `config.yaml` | the manifest, with a `chemprop_import` provenance block |
| `LICENSE` | the MIT licence of the published weights, Copyright (c) 2025 Jackson Burns |

The provenance block records the Zenodo address and the SHA-256 of the published file, the
licence and copyright notice, the citation, and the bond column map. The weights are
redistributed under their MIT licence; cite Burns et al. when using them.

**These are not Chemprop's tensors unchanged, and the two bond column orders are not the same.**
Chemprop orders its 14 bond columns null, bond type, conjugated, ring, stereo; this library
orders its 15 null, bond type, other bond type, stereo, conjugated, ring. The shipped
`input_projection.weight` is Chemprop's `W_i` with the bond columns permuted into this
library's order and a zero column inserted for "other bond type"
(`chemprop_bond_column_per_library_column()`, written out in `config.yaml` together with both
lists of column names). The zero column is exact rather than an approximation: Chemprop gives a
bond type outside its list no bond type bit at all. The atom columns and the other two
projections are copied as they are. Fed this library's features, the encoder is numerically
Chemprop's; fed Chemprop's features it is wrong by 0.3 to 1.3 per embedding value. The
featuriser was left alone and the weights moved, because a change to the featuriser would change
every model already trained with it.

### From the published file

The route the shipped checkpoint came by is kept, for provenance and so that it can be repeated.
The published file is `chemeleon_mp.pt`, Zenodo record 15460715 (DOI 10.5281/zenodo.15460715,
concept DOI 10.5281/zenodo.15426600, 34,859,448 bytes, SHA-256 `c376624d…c183651`, held in full
as `CHEMELEON_CHECKPOINT_SHA256`). It is not in this repository.

```python
from pathlib import Path

from molecular_mpnn import (
    ChemeleonCheckpoint,
    download_chemeleon_checkpoint,
    load_chemeleon_encoder,
    read_chemeleon_checkpoint,
    write_chemeleon_checkpoint,
)

checkpoint = download_chemeleon_checkpoint(Path("/some/scratch/chemeleon"))
# or, for a file that is already there:
checkpoint = ChemeleonCheckpoint(path=Path("/some/scratch/chemeleon/chemeleon_mp.pt"))

weights = read_chemeleon_checkpoint(checkpoint)  # translated, not yet in a module
encoder = load_chemeleon_encoder(checkpoint=checkpoint)
write_chemeleon_checkpoint(checkpoint, Path("/some/scratch/converted"))
```

The file's SHA-256 is checked on every read and it is unpickled with `weights_only=True`.
`scripts/convert_chemeleon_checkpoint.py --checkpoint <chemeleon_mp.pt>` rewrites the shipped
checkpoint; the conversion is deterministic, so a rerun reproduces the committed files byte for
byte (a test asserts this when the published file is available).

### Verified against chemprop

`scripts/compare_chemeleon_with_chemprop.py` runs 22 molecules through real chemprop's
CheMeleon route (`BondMessagePassing`, `MeanAggregation`, `MPNN.fingerprint`) and through this
library. Run on 2026-12-14 against chemprop 2.3.1 and again against 2.2.0, with identical
results:

| quantity | maximum absolute difference |
| --- | --- |
| atom and bond features, after the column map | 0 |
| embeddings, single precision | 1.8e-7 |
| embeddings, double precision | 2.2e-16 |
| embeddings with the bond columns left in Chemprop's order | 0.28 to 1.3 for every molecule that has a bond |

The embeddings have norms between 2.5 and 9, so the single precision difference is rounding.
`tests/data/chemeleon_reference.json` holds chemprop's features and a sample of its double
precision embeddings for those molecules. The test suite checks the shipped checkpoint against
it with no download: the largest difference is 2.3e-7 in single precision and 1.1e-16 with the
shipped float32 weights cast to double, and putting the shipped input projection back into
Chemprop's column order (the negative control) moves every molecule that has a bond by more
than 0.05. Two more tests read the published file itself and run when
`MOLECULAR_MPNN_CHEMELEON_CHECKPOINT` points at it.

### Open points

- The comparison covers 22 molecules chosen to reach every feature block. It is not a sweep
  over a dataset; a featuriser difference on an unusual molecule (RDKit version dependent
  hybridisation or stereo perception, say) would not show up in it.
- The reference was produced with RDKit 2026.9.2 and the tests pass under 2026.9.3. Features
  come from RDKit, so a future RDKit that perceives a molecule differently changes both this
  library and chemprop, but can make the stored reference stale.
- The zero "other bond type" column is a trainable parameter. Under fine-tuning it receives
  gradient from molecules with dative or other unlisted bond types, where Chemprop has no
  such parameter. Embeddings from the frozen encoder are unaffected.
- The head defaults here (one 2048-wide hidden layer) are the library's, not a fine-tuning
  recipe. The caller chooses the head and the training loop.
- The weights file adds 35 MB to the repository and to every wheel.
- The package version is still 0.1.0. A consumer that records the version as part of a
  featuriser identity sees no change, which is right (the featuriser did not change) but means
  the version does not tell the two API generations apart; pin by revision.
- Only the published bond-message, ReLU, directed, descriptor-free block is translated. Any
  other Chemprop checkpoint is refused rather than guessed at.
- `ty check` reports four errors in `tests/test_losses.py` and `tests/test_model.py` that
  predate this work (ty 1.4.0 on optional `.grad` and on a deliberately misspelt keyword).

## Development

```sh
uv sync --extra dev
uv run pytest
uv run python scripts/convert_chemeleon_checkpoint.py --checkpoint <chemeleon_mp.pt>  # regenerate
uv run ruff check . && uv run ruff format --check .
uv run ty check
```
