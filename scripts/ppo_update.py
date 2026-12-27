"""Run a single PPO update on real transitions from the engine."""
import json
import numpy as np
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "trainer" / "src"))
from trainer.ppo import PPOTrainer
from trainer.model import export_onnx

RUN_DIR = pathlib.Path(__file__).resolve().parents[1] / "runs" / "m2"
transitions_path = pathlib.Path(__file__).resolve().parents[1] / "engine" / "run" / "run" / "env_transitions.jsonl"

trainer = PPOTrainer(str(RUN_DIR))
lines = transitions_path.read_text(encoding="utf-8").splitlines()
transitions = [json.loads(l) for l in lines if l.strip()]
print(f"Transitions: {len(transitions)}")

obs = np.array([t["obs"] for t in transitions], dtype=np.float32)
kit_ids = np.zeros(len(transitions), dtype=np.int64)
rewards = np.array([t.get("reward", 0.0) for t in transitions], dtype=np.float32)
terminated = np.array([t.get("terminated", t.get("done", False)) for t in transitions])
truncated = np.array([t.get("truncated", False) for t in transitions])
actions = [t.get("actions", {}) for t in transitions]
values = trainer.rollout_values(obs, kit_ids)
advantages, returns = trainer.compute_gae(rewards, values, terminated, truncated)
old_log_probs = np.zeros(len(transitions), dtype=np.float32)

metrics = trainer.ppo_update(obs, kit_ids, actions, old_log_probs, advantages, returns, values[:len(transitions)])
metrics["reward_mean"] = float(rewards.mean())
metrics["reward_sum"] = float(rewards.sum())
trainer.log_metrics(metrics)
print(f"PPO update done! reward_mean={metrics['reward_mean']:.4f} reward_sum={metrics['reward_sum']:.4f}")

export_onnx(trainer.model, str(RUN_DIR / "policy_trained.onnx"), opset=17)
print("ONNX exported: policy_trained.onnx")
trainer.save_checkpoint(trainer.update_count)
