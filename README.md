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

## Do not compile this

`torch.compile` works — the forward pass traces into a single graph with no graph breaks — but
it **loses** at the sizes this model runs at, so nothing here enables it and nothing recommends
it.

Measured on one H200, full fits with a 50-epoch cap:

| dataset | eager | compiled (`dynamic=True`) |
|---|---|---|
| freesolv (490 train rows) | 2.0 s | 55.0 s |
| hiv (31,280 train rows), compiler already warm | 39.1 s | 35.1 s |

The warm-up is the whole story. Inductor has to trace the graph, build guards, generate code
and then invoke a C++ compiler for every kernel, which costs tens of seconds once. The model
itself is small — a handful of matmuls on a 300-wide hidden state, plus two `index_add`
scatters that inductor cannot fuse much — and a whole epoch is under a tenth of a second on the
median dataset. There is almost no per-call time to win, so the fixed cost never amortises. Only
at `hiv` scale, and only with the compiler already warm from an earlier fit in the same process,
does it come out ~10% ahead.

`dynamic=True` would be mandatory if you ever did compile: atom, edge and molecule counts differ
in nearly every batch, and static shapes would recompile continuously.

## Missing labels

A label matrix is `(molecules, targets)` with `NaN` wherever a molecule carries no label for a
target. The losses average over labelled entries only, so a multitask fit over a sparse label
matrix needs no further masking. A batch with no labelled entry at all raises
`NoLabelledEntriesError` rather than returning `NaN`, which is a mistake that otherwise
surfaces as a silently untrained network.

## Development

```sh
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```
