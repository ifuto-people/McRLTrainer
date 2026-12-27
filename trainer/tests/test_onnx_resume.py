"""ONNX export order and weight restore for session resume."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trainer.model import (  # noqa: E402
    CATEGORICAL_HEADS,
    GRU_HIDDEN,
    OBS_DIM,
    GruActorCritic,
    export_onnx,
    load_onnx_weights,
)


class OnnxResumeTest(unittest.TestCase):
    def test_export_output_order_matches_java_contract(self) -> None:
        import onnxruntime as ort

        model = GruActorCritic()
        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(pathlib.Path(tmp) / "policy.onnx")
            export_onnx(model, path, opset=17)
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            obs = np.zeros((1, 1, OBS_DIM), dtype=np.float32)
            kit = np.array([0], dtype=np.int64)
            hidden = np.zeros((1, 1, GRU_HIDDEN), dtype=np.float32)
            outputs = session.run(None, {"obs": obs, "kit_id": kit, "hidden_in": hidden})
            shapes = [tuple(np.asarray(item).shape) for item in outputs]
            expected = [
                (1, 1, GRU_HIDDEN),
                (1, 1, 1),
                (1, 1, 2),
                (1, 1, 2),
                *[(1, 1, CATEGORICAL_HEADS[name]) for name in CATEGORICAL_HEADS],
            ]
            self.assertEqual(shapes, expected)
            with torch.no_grad():
                eager = model(torch.from_numpy(obs), torch.from_numpy(kit), torch.from_numpy(hidden))
            np.testing.assert_allclose(outputs[0], eager["hidden_out"].numpy(), atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(outputs[1], eager["value"].numpy(), atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(outputs[4], eager["logits"]["move_x"].numpy(), atol=1e-5, rtol=1e-4)

    def test_restore_current_policy_matches_runtime(self) -> None:
        import onnxruntime as ort

        path = pathlib.Path(r"C:\McRLTrainer\runs\sword_v1\policy_current.onnx")
        if not path.is_file():
            self.skipTest("current policy is not present")
        model = GruActorCritic()
        load_onnx_weights(model, str(path))
        model.eval()
        rng = np.random.default_rng(3)
        obs = rng.standard_normal((1, 1, OBS_DIM), dtype=np.float32)
        kit = np.array([0], dtype=np.int64)
        hidden = np.zeros((1, 1, GRU_HIDDEN), dtype=np.float32)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        outputs = [np.asarray(item) for item in session.run(
            None, {"obs": obs, "kit_id": kit, "hidden_in": hidden})]
        with torch.no_grad():
            eager = model(torch.from_numpy(obs), torch.from_numpy(kit), torch.from_numpy(hidden))
        candidates = {
            "hidden": eager["hidden_out"].numpy(),
            "value": eager["value"].numpy(),
            "mean": eager["cont_mean"].numpy(),
            "logstd": eager["cont_log_std"].numpy(),
        }
        for name in CATEGORICAL_HEADS:
            candidates[name] = eager["logits"][name].numpy()
        for output in outputs:
            best = min(
                float(np.max(np.abs(tensor - output)))
                for tensor in candidates.values()
                if tensor.shape == output.shape
            )
            self.assertLess(best, 1e-4)


if __name__ == "__main__":
    unittest.main()
