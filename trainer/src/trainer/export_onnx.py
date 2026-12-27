"""Export the trained model to ONNX opset 17 (spec §9.5)."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from trainer.model import GruActorCritic, export_onnx, OBS_DIM, GRU_HIDDEN


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GRU Actor-Critic to ONNX")
    parser.add_argument("--checkpoint", type=str, default=None, help="path to .pt checkpoint")
    parser.add_argument("--output", type=str, default="policy.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model = GruActorCritic()
    if args.checkpoint and pathlib.Path(args.checkpoint).is_file():
        state = torch_load(args.checkpoint)
        model.load_state_dict(state["model"])
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint found — exporting with random init (for parity testing)")

    model.eval()
    export_onnx(model, args.output, args.opset)
    print(f"Exported: {args.output} (opset {args.opset})")

    # Write metadata
    meta = {
        "obs_dim": OBS_DIM,
        "gru_hidden": GRU_HIDDEN,
        "opset": args.opset,
        "input_names": ["obs", "kit_id", "hidden_in"],
        "output_names": ["hidden_out", "value", "cont_mean", "cont_log_std",
                         "logits_move_x", "logits_move_z", "logits_jump", "logits_lmb",
                         "logits_rmb", "logits_hotbar", "logits_f", "logits_e",
                         "logits_inv_op", "logits_inv_src", "logits_inv_tgt"],
        "input_shapes": {
            "obs": [1, 1, OBS_DIM],
            "kit_id": [1],
            "hidden_in": [1, 1, GRU_HIDDEN],
        },
    }
    meta_path = pathlib.Path(args.output).with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Metadata: {meta_path}")


def torch_load(path: str) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    main()
