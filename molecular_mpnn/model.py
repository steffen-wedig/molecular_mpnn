"""The directed message passing network of Yang et al. (2019).

Messages live on directed edges rather than atoms. The message arriving at edge ``(u, v)``
sums the hidden states of the edges entering ``u``, minus the state of the reverse edge
``(v, u)``, which is what keeps a message from walking straight back where it came from.
"""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from molecular_mpnn.featurization import (
    ATOM_FEATURE_LENGTH,
    BOND_FEATURE_LENGTH,
    BatchedMolecularGraph,
)

AggregationKind = Literal["mean", "sum", "norm"]


class DirectedMessagePassingConfig(BaseModel):
    """Published Chemprop defaults, as explicit fields so a run's settings are readable.

    The whole config is hashed into the arm identity by the caller, so every field here has to
    be one that changes the fitted model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    hidden_size: int = Field(default=300, gt=0)
    message_passing_steps: int = Field(default=3, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    #: 0.0 is plain ReLU, which is what Chemprop uses. A positive slope makes it LeakyReLU.
    activation_negative_slope: float = Field(default=0.0, ge=0.0)
    #: Chemprop 2.x defaults to "norm" (sum divided by aggregation_norm). "mean" was the v1
    #: default; quoting it would describe a package nobody installs today.
    aggregation: AggregationKind = "norm"
    aggregation_norm: float = Field(default=100.0, gt=0.0)
    feed_forward_layers: int = Field(default=2, gt=0)
    feed_forward_hidden_size: int | None = Field(default=None, gt=0)
    bias: bool = False

    @property
    def readout_hidden_size(self) -> int:
        return self.feed_forward_hidden_size or self.hidden_size


class DirectedMessagePassingEncoder(nn.Module):
    """Molecule to a fixed-width vector."""

    def __init__(self, config: DirectedMessagePassingConfig) -> None:
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(
            ATOM_FEATURE_LENGTH + BOND_FEATURE_LENGTH,
            config.hidden_size,
            bias=config.bias,
        )
        self.message_projection = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.bias
        )
        self.output_projection = nn.Linear(
            ATOM_FEATURE_LENGTH + config.hidden_size, config.hidden_size
        )
        self.activation = nn.LeakyReLU(config.activation_negative_slope)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, batch: BatchedMolecularGraph) -> torch.Tensor:
        atom_features = batch.atom_features
        atom_count = atom_features.shape[0]
        edge_count = batch.edge_features.shape[0]

        if edge_count == 0:
            # A batch of bondless molecules: every message is zero, only the atom features speak.
            atom_messages = atom_features.new_zeros(
                (atom_count, self.config.hidden_size)
            )
        else:
            edge_inputs = torch.cat(
                [atom_features[batch.edge_source_atoms], batch.edge_features], dim=1
            )
            # The residual added at every step is the PRE-activation projection, and the
            # activation is applied after the sum. Adding the post-activation tensor instead
            # looks equivalent and is not: it is non-negative and smaller, which damps the
            # residual. Measured against chemprop 2.3.1 with tied weights, the two conventions
            # differ by 5.9e-2 in the atom states, and under chemprop's own defaults (norm
            # aggregation, batch 64) that cost 4.7 pooled seed standard deviations of FreeSolv
            # RMSE. With this ordering the atom states agree to 6e-8, i.e. float32 epsilon.
            initial_edge_states = self.input_projection(edge_inputs)
            edge_states = self.activation(initial_edge_states)

            for _ in range(self.config.message_passing_steps - 1):
                incoming = self._sum_into_atoms(
                    edge_states, batch.edge_target_atoms, atom_count
                )
                # Everything entering the source atom, except the way back along this bond.
                messages = (
                    incoming[batch.edge_source_atoms]
                    - edge_states[batch.reverse_edge_index]
                )
                edge_states = self.activation(
                    initial_edge_states + self.message_projection(messages)
                )
                edge_states = self.dropout(edge_states)

            atom_messages = self._sum_into_atoms(
                edge_states, batch.edge_target_atoms, atom_count
            )

        atom_states = self.activation(
            self.output_projection(torch.cat([atom_features, atom_messages], dim=1))
        )
        atom_states = self.dropout(atom_states)
        return self._pool_over_molecules(atom_states, batch)

    @staticmethod
    def _sum_into_atoms(
        edge_states: torch.Tensor, target_atoms: torch.Tensor, atom_count: int
    ) -> torch.Tensor:
        summed = edge_states.new_zeros((atom_count, edge_states.shape[1]))
        return summed.index_add(0, target_atoms, edge_states)

    def _pool_over_molecules(
        self, atom_states: torch.Tensor, batch: BatchedMolecularGraph
    ) -> torch.Tensor:
        pooled = atom_states.new_zeros((batch.molecule_count, atom_states.shape[1]))
        pooled = pooled.index_add(0, batch.molecule_index_per_atom, atom_states)
        if self.config.aggregation == "sum":
            return pooled
        if self.config.aggregation == "norm":
            return pooled / self.config.aggregation_norm
        atom_counts = pooled.new_zeros(batch.molecule_count).index_add(
            0,
            batch.molecule_index_per_atom,
            atom_states.new_ones(atom_states.shape[0]),
        )
        return pooled / atom_counts.clamp_min(1.0).unsqueeze(1)


class DirectedMessagePassingNetwork(nn.Module):
    """Encoder plus a feed-forward head, predicting ``output_size`` values per molecule.

    The head emits raw values. A classification caller applies the sigmoid itself, so that the
    loss can use the numerically stable logit form while the stored predictions are
    probabilities.
    """

    def __init__(self, config: DirectedMessagePassingConfig, output_size: int) -> None:
        super().__init__()
        if output_size <= 0:
            raise ValueError(f"output_size must be positive, got {output_size}")
        self.config = config
        self.output_size = output_size
        self.encoder = DirectedMessagePassingEncoder(config)

        layers: list[nn.Module] = [nn.Dropout(config.dropout)]
        input_size = config.hidden_size
        for _ in range(config.feed_forward_layers - 1):
            layers.append(nn.Linear(input_size, config.readout_hidden_size))
            layers.append(nn.LeakyReLU(config.activation_negative_slope))
            layers.append(nn.Dropout(config.dropout))
            input_size = config.readout_hidden_size
        layers.append(nn.Linear(input_size, output_size))
        self.head = nn.Sequential(*layers)

    def forward(self, batch: BatchedMolecularGraph) -> torch.Tensor:
        return self.head(self.encoder(batch))
