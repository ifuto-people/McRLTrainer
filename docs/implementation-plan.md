# McRLTrainer 実装計画（PROJECT_SPEC v7 対応）

- リポジトリ: `C:\McRLTrainer`（本計画は §2 の構成に従う）
- Java: `C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot`（JDK 21 LTS。システム既定の25は使わない）
- Python: `uv` で 3.11.18 を取得（失敗時は §1.1 の手順で報告・承認待ち）
- 方針: 仕様 §16 のループ（縦スライス → テスト → 証跡 → AC照合）をマイルストーンごとに実行

## M0 — Skeleton and performance spike

1. リポジトリ骨格: §2 のディレクトリ、`versions.toml`、lock ファイル方針
2. EnvMod Gradle スケルトン
   - `gradle-wrapper.properties` → Gradle 9.2.1
   - Fabric Loom `net.fabricmc.fabric-loom-remap` 1.14、Yarn `1.21.1+build.3`、Loader 0.20.1
   - `fabric.mod.json`（entrypoint: bootstrap）
   - 依存ロック + `--write-verification-metadata sha256`
3. Bootstrap/Platform: Fabric server entrypoint、`server.properties`/gamerule preset 適用、`save-off` 相当
4. M0 spike A: VirtualPlayer（ServerPlayerEntity 派生）+ NullConnection + `PlayerInputC2SPacket` 経路の実在確認（`ServerPlayNetworkHandler` の実際の descriptor を engine_audit.md に記録）。到達不能なら §4.1 どおり M1 停止 + 代替設計報告
5. M0 spike B: lockstep tick gate（Mixin で server loop に注入、`/tick` 非依存）。`step(action)` キュー→N tick 進行→obs/hash
6. `--benchmark`: 1200 virtual ticks 計測（>120 virtual TPS 目標）、HardwareProbe、`sys_metrics.jsonl`
7. Python スケルトン: `uv` lock（torch 2.9.0 CPU, gymnasium 1.4.0, onnx 1.19.0, onnxruntime 1.24.2 Java は Maven で M0 解決確認）、`train --benchmark` 最小CLI
8. Dashboard 最小パネル: FastAPI + Chart.js 4.5.1 同梱、127.0.0.1
9. AC 照合: §15 M0 AC-1..8 を全てログ/テストで確認

## M1 — Environment and sword kit

1. Arena テンプレート（flat/hill/pillars/walls、24〜48方形、対角スポーン、custom dimension `min_y=0 height=64`、pregen、save-off）
2. Reset: block snapshot / entities / projectiles / scheduled ticks / kit state / score 復元 +冪等テスト
3. ObsBuilder: 450 float レイアウト確定 → `obs_layout.json` / `docs/obs_schema.md`。FOV 110°/70° + eye→AABB raycast LOS、非可視ゼロ埋め+last-seen
4. ActionApplier/ActionMasker: §6.1 heads、`action_schema.json`、LMB は cooldown でも mask しない
5. Motor Layer: §6.3 全パラメータ、仮想tick駆動、分布テスト（KS）
6. HumanBot 4 profile、sword kit YAML + parity テスト（実クライアント記録との突合）
7. Replay JSON.gz（kit_id 付き）
8. AC §15 M1 照合

## M2 — PPO end-to-end

1. `model.py`（466→256→GRU128→multi-head + 2 Gaussian + critic）、`ppo.py`、`rollout.py`（chunk64 / bootstrap 区別）
2. `export_onnx.py`（opset17、norm fold）、Java `OnnxPolicy`（threads=1）+ parity テスト atol1e-5/rtol1e-4
3. IPC rollout ring buffer、checkpoint/resume（atomic、SHA-256 manifest、portable）
4. Time-limit bootstrap（最優先、unit + integration テスト）
5. axe kit、dashboard train/eval パネル
6. AC §15 M2 照合（HumanBot 勝率>60% ×2 キット、信頼区間付き）

## M3 — Multi-kit, league, operations

1. engine audit（crystal/mace/uhc の vanilla hook 確認 → `docs/engine_audit.md`）
2. uhc/crystal/mace kit + parity
3. League（snapshot pool 16、exploiter、PFSP風サンプリング）、Elo（kit別、timeout=0.5 スコア別集計）、非推移性モニタ
4. Governor（§11 制約、段階的負荷調整、watchdog）
5. `--forever`/resume/sync bundle/サービス登録スクリプト
6. Dashboard 全パネル、reward hacking monitor
7. kit_06〜09 は `BLOCKED_BY_USER_INPUT`（定義受領まで enabled:false）
8. Human input 実データ不在 → AC-4 は blocked として明示

## リスクと停止条件（仕様どおり）

- FakePlayer/NullConnection で通常入力経路が構築できない → M0 で停止、代替設計報告
- >120 virtual TPS が全ヘルス制約下で不達 → M0 FAIL を実測付きで報告
- 依存バージョンが解決不能 → 無断変更せず報告・承認待ち
- kit_06〜09 定義と人間入力データ不在 → M3 一部 AC は BLOCKED_BY_USER_INPUT として報告
