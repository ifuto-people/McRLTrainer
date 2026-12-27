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
        cont_log_std = self.continuous_log_std.clamp(min=-3.0).expand(batch_size, seq_len, -1)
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


ONNX_OUTPUT_NAMES = ["hidden_out", "value", "cont_mean", "cont_log_std"] + [
    f"logits_{name}" for name in CATEGORICAL_HEADS
]


class _OnnxTuple(nn.Module):
    """Return the Java inference contract as a tuple. Dict outputs keep insertion order."""

    def __init__(self, model: GruActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        obs: torch.Tensor,
        kit_id: torch.Tensor,
        hidden_in: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        out = self.model(obs, kit_id, hidden_in)
        return (
            out["hidden_out"],
            out["value"],
            out["cont_mean"],
            out["cont_log_std"],
            *[out["logits"][name] for name in CATEGORICAL_HEADS],
        )


def export_onnx(model: GruActorCritic, path: str, opset: int = 17) -> None:
    """Export to ONNX opset 17. Output order matches OnnxPolicy (spec §9.5)."""
    obs = torch.randn(1, 1, OBS_DIM)
    kit_id = torch.zeros(1, dtype=torch.int64)
    hidden = torch.zeros(1, 1, GRU_HIDDEN)
    wrapped = _OnnxTuple(model)
    wrapped.eval()

    torch.onnx.export(
        wrapped,
        (obs, kit_id, hidden),
        path,
        opset_version=opset,
        input_names=["obs", "kit_id", "hidden_in"],
        output_names=ONNX_OUTPUT_NAMES,
        dynamic_axes={
            "obs": {1: "seq"},
            "hidden_in": {1: "batch"},
            "hidden_out": {1: "batch"},
            "value": {1: "seq"},
        },
        do_constant_folding=True,
        dynamo=False,
    )


def load_onnx_weights(model: GruActorCritic, path: str) -> None:
    """Restore actor-critic weights from an exported policy, including older graphs."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    onnx_model = onnx.load(path, load_external_data=True)
    weights = {init.name: numpy_helper.to_array(init) for init in onnx_model.graph.initializer}
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    for key, tensor in list(state.items()):
        array = weights.get(key)
        if array is not None and tuple(array.shape) == tuple(tensor.shape):
            state[key] = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))

    transposed = {
        "encoder.0.weight": "val_7",
        "heads.move_x.weight": "val_64",
        "heads.move_z.weight": "val_66",
        "heads.jump.weight": "val_68",
        "heads.lmb.weight": "val_70",
        "heads.rmb.weight": "val_72",
        "heads.hotbar.weight": "val_74",
        "heads.f.weight": "val_76",
        "heads.e.weight": "val_78",
        "heads.inv_op.weight": "val_80",
        "heads.inv_src.weight": "val_82",
        "heads.inv_tgt.weight": "val_84",
        "continuous_mean.weight": "val_86",
        "critic.weight": "val_93",
    }
    for key, src in transposed.items():
        if key in weights and tuple(weights[key].shape) == tuple(state[key].shape):
            continue
        array = weights.get(src)
        if array is None:
            array = weights.get(key)
        if array is None:
            raise KeyError(f"ONNX weight missing for {key}")
        array = np.array(array, dtype=np.float32, copy=True)
        if tuple(array.shape) == tuple(reversed(tuple(state[key].shape))):
            array = array.T.copy()
        if tuple(array.shape) != tuple(state[key].shape):
            raise ValueError(f"ONNX weight shape mismatch for {key}: {array.shape}")
        state[key] = torch.from_numpy(array)

    if "continuous_mean.bias" not in weights:
        state["continuous_mean.bias"] = torch.zeros_like(state["continuous_mean.bias"])

    hidden = GRU_HIDDEN
    bias = weights.get("val_48")
    if bias is not None and "gru.bias_ih_l0" not in weights:
        packed = np.array(bias, dtype=np.float32).reshape(2, 3 * hidden)
        state["gru.bias_ih_l0"] = torch.from_numpy(_onnx_gru_bias_to_torch(packed[0], hidden))
        state["gru.bias_hh_l0"] = torch.from_numpy(_onnx_gru_bias_to_torch(packed[1], hidden))

    missing = [key for key, tensor in model.state_dict().items()
               if key not in state or tuple(state[key].shape) != tuple(tensor.shape)]
    if missing:
        raise KeyError(f"ONNX restore incomplete: {missing}")
    model.load_state_dict(state)


def _onnx_gru_bias_to_torch(block: "np.ndarray", hidden: int) -> "np.ndarray":
    import numpy as np
    update, reset, new = block[0:hidden], block[hidden:2 * hidden], block[2 * hidden:3 * hidden]
    return np.concatenate([reset, update, new]).astype(np.float32)
