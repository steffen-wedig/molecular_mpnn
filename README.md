# dmpnn

The directed message passing neural network of Yang et al. (2019) — the Chemprop architecture —
as a small library with four dependencies: torch, RDKit, numpy and pydantic.

It exists because the `chemprop` package carries thirteen core requirements, and a project that
only wants the model pays for the command-line interface (`ConfigArgParse`, `rich`), the data
splitting (`astartes[molecules]`, and with it `aimsim_core`, `mordredcommunity`, `padelpy`,
`mhfp`), the RDKit-2D feature path (`descriptastorus`), attribution (`myerson`), a trainer
(`lightning`) and a featuriser that pins RDKit to an exact version (`cuik_molmaker_pin`). That
last one is the awkward part for a project holding its own RDKit pin, because an RDKit change
moves canonical SMILES and therefore dataset identities.

This library carries the model, the featuriser and the masked losses, and nothing else. Training
loops, folds and scoring belong to the caller.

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

## CheMeleon pretrained weights

The encoder can start from CheMeleon (Burns et al., J. Chem. Inf. Model. 2026, 66, 10692), a
Chemprop message passing block pretrained on one million PubChem molecules to regress 1613
Mordred descriptors. The published file is `chemeleon_mp.pt`, version 2 of Zenodo accession
10.5281/zenodo.15426600 (record 15460715, 34,859,448 bytes, SHA-256
`c376624d…c183651`, held in full as `CHEMELEON_CHECKPOINT_SHA256`). It is not in this repository.

```python
from pathlib import Path

from molecular_mpnn import (
    CHEMELEON_CONFIG,
    ChemeleonCheckpoint,
    download_chemeleon_checkpoint,
    load_chemeleon_encoder,
    load_chemeleon_network,
)

checkpoint = download_chemeleon_checkpoint(Path("/some/scratch/chemeleon"))
# or, for a file that is already there:
checkpoint = ChemeleonCheckpoint(path=Path("/some/scratch/chemeleon/chemeleon_mp.pt"))

encoder = load_chemeleon_encoder(checkpoint).eval()  # molecules -> (molecules, 2048)
network = load_chemeleon_network(checkpoint, output_size=1)  # pretrained encoder, fresh head
network = load_chemeleon_network(
    checkpoint,
    output_size=1,
    config=CHEMELEON_CONFIG.model_copy(update={"dropout": 0.1}),
)
```

`CHEMELEON_CONFIG` is `hidden_size=2048`, `message_passing_steps=6`, `aggregation="mean"`,
`bias=False`, `dropout=0.0`, `activation_negative_slope=0.0`. The loaders read these from the
file and refuse a config that disagrees on any of them except dropout; the head fields are free,
because the pretraining head is not published. The file's SHA-256 is checked on every load and
it is unpickled with `weights_only=True`.

The weights are translated on import, not copied. Chemprop orders the bond columns null, bond
type, conjugated, ring, stereo (14 columns); this library orders them null, bond type, other
bond type, stereo, conjugated, ring (15). The import permutes the bond columns of the input
projection and adds a zero column for "other bond type". That column is exact rather than an
approximation: Chemprop gives a bond type outside its list no bond type bit at all.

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
`tests/data/chemeleon_reference.json` holds chemprop's features and a sample of its embeddings
for those molecules. The feature tests always run; the embedding test runs when
`MOLECULAR_MPNN_CHEMELEON_CHECKPOINT` points at the downloaded file.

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
- The fine-tuning recipe of the paper (its Supporting Information S5) was not available when
  this was written, so the head defaults here (one 2048-wide hidden layer) are the library's,
  not a verified reproduction of the paper's fine-tuning settings.
- Only the published bond-message, ReLU, directed, descriptor-free block is translated. Any
  other Chemprop checkpoint is refused rather than guessed at.
- `ty check` reports four errors in `tests/test_losses.py` and `tests/test_model.py` that
  predate this work (ty 1.4.0 on optional `.grad` and on a deliberately misspelt keyword).

## Development

```sh
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```
