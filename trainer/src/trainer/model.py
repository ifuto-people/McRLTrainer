"""GRU Actor-Critic model for Minecraft 1.21.1 vanilla PvP (spec §9.1).

Architecture:
  obs: float32[450] → kit_id: int64 → embedding(16)
  encoder: Linear(466→256) + LayerNorm + Tanh
  recurrent: GRU(128, 1 layer)
  actor: multi-head categorical + 2 continuous Gaussian heads
  critic: scalar value
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

# ── Action head definitions (spec §6.1) ──
CATEGORICAL_HEADS = {
    "move_x": 3,       # none, A, D
    "move_z": 3,       # none, W, S
    "jump": 2,         # 0, 1
    "lmb": 2,          # 0, 1
    "rmb": 2,          # 0, 1
    "hotbar": 10,      # no_change, slot1..9
    "f": 2,            # 0, 1
    "e": 2,            # 0, 1
    "inv_op": 4,       # none, move, swap, drop
    "inv_src": 46,     # screen-handler logical slot IDs (1.21.1)
    "inv_tgt": 46,
}
CONTINUOUS_HEADS = ["mouse_yaw", "mouse_pitch"]  # tanh-squashed Gaussian
OBS_DIM = 450
KIT_EMBED_DIM = 16
ENCODER_OUT = 256
GRU_HIDDEN = 128


class GruActorCritic(nn.Module):
    """Recurrent Actor-Critic for Minecraft vanilla PvP."""

    def __init__(self, obs_dim: int = OBS_DIM, kit_embed: int = KIT_EMBED_DIM) -> None:
        super().__init__()
        input_dim = obs_dim + kit_embed  # 450 + 16 = 466
        self.kit_embedding = nn.Embedding(9, kit_embed)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, ENCODER_OUT),
            nn.LayerNorm(ENCODER_OUT),
            nn.Tanh(),
        )
        self.gru = nn.GRU(ENCODER_OUT, GRU_HIDDEN, batch_first=True)

        # Categorical actor heads
        self.heads = nn.ModuleDict({
            name: nn.Linear(GRU_HIDDEN, size) for name, size in CATEGORICAL_HEADS.items()
        })
        # Continuous heads (yaw, pitch): mean + log_std
        self.continuous_mean = nn.Linear(GRU_HIDDEN, len(CONTINUOUS_HEADS))
        self.continuous_log_std = nn.Parameter(torch.zeros(len(CONTINUOUS_HEADS)))
        # Critic
        self.critic = nn.Linear(GRU_HIDDEN, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal init with per-head gain (spec §9.1)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
        # Smaller init for action heads
        for head in self.heads.values():
            nn.init.orthogonal_(head.weight, gain=0.01)
        nn.init.orthogonal_(self.continuous_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(
        self,
        obs: torch.Tensor,          # [batch, seq, 450]
        kit_id: torch.Tensor,       # [batch, 1] int64
        hidden_in: torch.Tensor,    # [1, batch, 128]
    ) -> dict[str, torch.Tensor]:
        """Forward pass. Returns logits per head + continuous params + critic value + hidden_out."""
        batch_size, seq_len = obs.shape[0], obs.shape[1]
        kit_emb = self.kit_embedding(kit_id)  # [batch, 16]
        kit_emb = kit_emb.unsqueeze(1).expand(-1, seq_len, -1)  # [batch, seq, 16]
        x = torch.cat([obs, kit_emb], dim=-1)  # [batch, seq, 466]
        encoded = self.encoder(x)  # [batch, seq, 256]
        gru_out, hidden_out = self.gru(encoded, hidden_in)  # [batch, seq, 128]

        logits = {name: head(gru_out) for name, head in self.heads.items()}
        cont_mean = self.continuous_mean(gru_out)
        cont_log_std = self.continuous_log_std.expand(batch_size, seq_len, -1)
        value = self.critic(gru_out)  # [batch, seq, 1]

        return {
            "logits": logits,
            "cont_mean": cont_mean,
            "cont_log_std": cont_log_std,
            "value": value,
            "hidden_out": hidden_out,
        }

    def get_action(
        self,
        obs: torch.Tensor,       # [1, 1, 450]
        kit_id: torch.Tensor,    # [1]
        hidden_in: torch.Tensor, # [1, 1, 128]
        action_masks: dict[str, torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> tuple[dict[str, int], torch.Tensor, float, torch.Tensor]:
        """Single-step inference for Java ONNX parity testing."""
        with torch.no_grad():
            out = self.forward(obs, kit_id, hidden_in)

        actions: dict[str, int] = {}
        total_log_prob = 0.0

        for name, size in CATEGORICAL_HEADS.items():
            logits = out["logits"][name][0, 0]  # [size]
            if action_masks and name in action_masks:
                logits = logits.masked_fill(~action_masks[name], -1e9)
            dist = Categorical(logits=logits)
            if deterministic:
                action_idx = logits.argmax()
            else:
                action_idx = dist.sample()
            actions[name] = action_idx.item()
            total_log_prob += dist.log_prob(action_idx).item()

        mean = out["cont_mean"][0, 0]  # [2]
        log_std = out["cont_log_std"][0, 0]
        std = log_std.exp()
        cont_dist = Normal(mean, std)
        if deterministic:
            cont_action = mean
        else:
            cont_action = cont_dist.sample()
        # tanh squash
        cont_action = torch.tanh(cont_action)
        total_log_prob += cont_dist.log_prob(cont_action).sum().item()

        actions["mouse_yaw"] = cont_action[0].item()
        actions["mouse_pitch"] = cont_action[1].item()
        value = out["value"][0, 0, 0].item()

        return actions, out["hidden_out"], total_log_prob, torch.tensor(value)


def export_onnx(model: GruActorCritic, path: str, opset: int = 17) -> None:
    """Export to ONNX opset 17 with normalization folded in (spec §9.5)."""
    obs = torch.randn(1, 1, OBS_DIM)
    kit_id = torch.zeros(1, dtype=torch.int64)
    hidden = torch.zeros(1, 1, GRU_HIDDEN)

    torch.onnx.export(
        model,
        (obs, kit_id, hidden),
        path,
        opset_version=opset,
        input_names=["obs", "kit_id", "hidden_in"],
        output_names=["hidden_out", "value", "cont_mean", "cont_log_std"]
            + [f"logits_{name}" for name in CATEGORICAL_HEADS],
        dynamic_axes={
            "obs": {1: "seq"},
            "hidden_in": {1: "batch"},
            "hidden_out": {1: "batch"},
            "value": {1: "seq"},
        },
        do_constant_folding=True,
    )
