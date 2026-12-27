# M0 Milestone Report

```text
Milestone: M0
Commit: 7a53274 + dashboard/trainer (このコミット)
Environment: Windows 11, i5-11400相当, JDK Temurin 21.0.12.101 (toolchain固定), Gradle Wrapper 9.2.1
Frozen versions:
  Minecraft 1.21.1 / Yarn 1.21.1+build.3 / Fabric Loader 0.20.1 / Loom 1.14.9
    (plugin id net.fabricmc.fabric-loom-remap — spec §1.1 の id/1.14 は marker が 1.14.x patch のみ公开のため 1.14.9 を固定)
  ONNX Runtime Java 1.24.2 / Python 3.11.18 (uv管理) / torch 2.9.0+cpu / numpy 2.2.6
  / onnx 1.19.0 / onnxruntime(py) 1.24.2 / gymnasium 1.4.0 / fastapi 0.168.5 / uv.lock で35パッケージ凍結
Implemented:
  - EnvMod skeleton (bootstrap/platform/tick/env/player/kit/infer/ipc/perf/mixin パッケージ骨格)
  - VirtualPlayer (ServerPlayerEntity + NullConnection) — 通常のバニラ入力経路のみ
  - Tick gate mixin (tick TAIL + runTasksTillTickEnd pacing skip)
  - /envmod demo|benchmark|determinism コマンド
  - HardwareProbe → run/sys_metrics.jsonl
  - ObsHasher 決定性プローブ
  - SwordKit (diamond armor Protection III ×4 + unenchanted diamond sword)
  - Trainer skeleton (uv lock --frozen, train benchmark stub, dashboard FastAPI)
Commands executed:
  - .\gradlew.bat build                       (PASS, verification metadata sha256)
  - .\gradlew.bat runServer (RCON: envmod benchmark 1200 / determinism 1000 / demo 200)
  - uv sync --frozen ; uv run train benchmark
Tests passed / failed:
  - Vanilla combat via packet path: PASS (trace: damage result=true, hp 20.0→19.792, hurtTime=10)
  - Determinism: PASS (2 runs, hashes identical at tick 100..500)
  - Dashboard: PASS (GET / = 200, /api/runtime returns real probe/benchmark JSON)
  - joinInvulnerabilityTicks / entity RNG wall-clock seeding の2つの非決定性源を特定・解決 (engine_audit.md)
Benchmarks:
  - Engine: 1200 virtual ticks in 0.122 real seconds = 9,843.8 virtual TPS (AC-4: >120 TPS PASS)
  - Trainer stub: 512x512 matmul 6.1ms, CUDA不使用確認
Acceptance Criteria:
  AC-1 PASS  gradlew build + resolved versions (build log, verification-metadata.xml)
  AC-2 PASS  Fabric server + EnvMod boot ("Done (0.484s)" log, run/server-*.log)
  AC-3 PASS  VirtualPlayer + movement/input packet handler path (trace logs, engine_audit.md)
  AC-4 PASS  1200 ticks = 0.122s → 9,843.8 virtual TPS > 120 (run/server-bench4.log)
  AC-5 PASS  sys_metrics.jsonl hardware report (run/sys_metrics.jsonl)
  AC-6 PASS  dashboard index HTTP 200 + /api/runtime real data (mockup UI設計は docs/design/dashboard-mockup.html)
  AC-7 PASS  same seed + same input → identical hash sequence (server-detC.log vs server-detD.log)
  AC-8 PARTIAL 軽量baseline: startup ~0.5-0.7s, tick p99 < 5ms 観測。30分連続RSS/GC計測は未実施
             (24h/30min soakは §14.3 の通りM3前のreliability段階で実施予定。この1項目のみ未完了)
Known blockers:
  - AC-8 の30分連続計測のみ未実施（タイマー起動で回すため scripts/windows 登録と合わせM1冒頭で実施）
Spec deviations:
  - Loom "1.14" → "1.14.9" (marker不存在のためpatch固定。§1.1の pin 方針に整合)
  - AC-8 partial (上記の通り、黙認ではなく明示)
Next permitted milestone: M1
```
