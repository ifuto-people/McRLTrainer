# PROJECT_SPEC v7 — Minecraft Vanilla Fabric PvP Self-Play RL Trainer

- **仕様バージョン:** v7
- **対象Minecraft:** Java Edition **1.21.1 固定**
- **最終更新:** 2026-12-27
- **ステータス:** 実装契約ドラフト（M0開始可能。M3は未提示の4キット定義が揃うまで受入不可）

> この文書はUTF-8のMarkdownテキストです。GGUFではありません。GGUFは主にLLMの重み・メタデータを格納するモデル形式であり、本プロジェクトの文書形式やJava推論モデル形式には使用しません。設計文書は `PROJECT_SPEC.md`、Java推論モデルはONNX、学習再開用状態はPyTorchチェックポイントとして保存します。

---

## 0. 目的・非交渉条件

### 0.1 目的

Minecraft Java Edition 1.21.1のプライベートなローカル検証環境で、1対1 PvPを継続的に学習・評価する自己対戦RLトレーナーを構築する。AIの方策はLLMではなく、PyTorchで学習しONNXへエクスポートした独自ニューラルネットワークとする。サーバー側JavaプロセスでONNX Runtime Javaを用いて推論する。

本プロジェクトはM0→M1→M2→M3で完結する。各マイルストーンは、全Acceptance Criteria (AC) が実測ログとテストで満たされるまで次へ進まない。

### 0.2 非交渉条件

1. **ゲームエンジン:** Mojang Vanilla Minecraft Java 1.21.1 + 自作Fabric Mod `EnvMod` のみ。
   - Minestom、MinestomPvP、Paper、Spigot、Folia、外部サーバーフォーク、NMSは使用禁止。
   - 戦闘処理はMinecraft 1.21.1本体の実装を使用する。
   - Mod内で攻撃ダメージ、攻撃クールダウン、ノックバック、クリティカル、爆発ダメージを独自再実装しない。
2. **バージョン:** Minecraft、Java、Fabric Loader、Loom、Yarn、Gradle、Mod、Pythonパッケージ、Nodeパッケージ、ONNX Runtimeのバージョンを固定する。依存ロックファイルとSHA-256を保存する。API互換をソース・実ビルド・起動テストで確認し、推測でAPIを呼ばない。
3. **推論:** Java側ONNX Runtime CPU推論。LLM、外部推論API、GPU、CUDA、ROCm、AMD GPUは使用しない。
4. **性能目標:** 観測構築＋ONNX推論＋行動サンプリング＋Motor Layer適用の平均計算時間を0.3 ms以内にする。実測値を必ず記録する。0.3 ms超過時は決定間隔を1 tickから2 tickへ緩和する。ただし間隔変更で1回あたりの処理時間が改善したと偽ってはならない。`decision_latency_ms` と `amortized_ms_per_sim_tick` を別々に記録する。
5. **観測公平性:** 敵の現在位置・姿勢・装備等は、FOV円錐内かつLOSありの場合だけ現在値を観測可能とする。非可視時は現在値をゼロ埋めし、可視フラグ、最後に見た位置、最後に見てからの経過tickだけを返す。壁越しの現在位置・状態を観測させない。
6. **HP観測:** 敵HPの直接観測はキットごとの設定で制御する。初期値は sword/uhc/crystal/mace=true、axe=false。残り4キットは定義時に決める。可視条件を満たさない敵のHPは現在値を漏らさず、必要なら最後に見た時点の値と経過tickのみ返す。`enemy_hp_direct=true` はサーバー計測値を利用する実験上の特権観測であり、通常プレイヤーと同等の公平性を主張するベンチマークでは別途 `public_only` 設定で評価する。
7. **地形:** 観測地形は自己の周辺に限定する。
8. **行動:** Botは通常プレイヤーが行う入力に相当する操作のみを使う。WASD/Space/Shift相当の移動入力、左・右クリック、ホットバー、F/E、インベントリ操作、マウス回転をMotor Layer経由で適用する。攻撃・アイテム使用・ブロック操作を内部ダメージAPI等の直呼びで解決するチート実装は禁止。通常のサーバー入力処理経路に通ることを統合テストで検証する。
9. **Motor Layer:** 全行動を通す。Motor Layer OFFの比較実験でも、入力・遅延・角速度・クリック・適用結果の全ログを残す。
10. **ポータビリティ:** すべての成果物を `run_dir` 相対パスで保存する。絶対パスをrun metadataやcheckpointに埋め込まない。
11. **利用範囲:** 本システムはユーザーが管理するローカル・プライベート検証サーバー専用。公開サーバーへの自動接続、アンチチート回避、検出回避、隠し情報取得は実装しない。Human-Likeness指標は隔離された実験環境での入力モデル評価に限定し、第三者サーバーで人間を装う用途に使用しない。

### 0.3 旧仕様の置換ルール

- v2のMinestom/Paper構成、v3のMinestomPvP、v5以前のMinestom構成はすべて廃止。
- v5/v6のMinecraft Vanilla + Fabric方針を採用し、対象バージョンを1.21.1に固定。
- v3の5キット名 sword/axe/uhc/crystal/mace は維持。
- v3の「9キット」という要求も維持するが、残り4キットの名前・ルールは未提示のため、仮名を作って実装してはならない。
- v4のTime-limit truncation bootstrap、Exploiter、エピソード長カリキュラム、Entropy floor、非推移性計測を採用。
- v6のVanilla Fabric、エフェメラルワールド、軽量化計測、JVMプール方針を採用。

---

## 1. 固定技術スタックと依存ロック

### 1.1 基本バージョン

| 項目 | 固定値 / 方針 | 備考 |
|---|---|---|
| Minecraft | `1.21.1` | 変更禁止。更新は別の明示タスク |
| Java | `21 LTS` | 起動JVM・Gradle toolchainとも21 |
| Gradle Wrapper | `9.2.1` | `gradle-wrapper.properties`をコミット |
| Fabric Loom | `1.14` | 1.21.1はobfuscated版。`net.fabricmc.fabric-loom-remap` plugin IDを使用し、実際に解決・ビルド確認する |
| Yarn mappings | `1.21.1+build.3` | Yarn 1.21.1公開buildを固定 |
| Fabric Loader | `0.20.1` | 実際の1.21.1起動テストをM0で行う |
| Fabric API | **依存しない** | Raw MixinとFabric Loaderを原則使用 |
| ONNX Runtime Java | `1.24.2` CPU artifact | Maven Central `com.microsoft.onnxruntime:onnxruntime` |
| ONNX opset | `17` | Python exportとJava loadの互換テスト必須 |
| Python | `3.11.18` | `uv`で管理。OS別インタープリター取得可否をM0で確認 |
| PyTorch | `2.9.0` CPU | GPU backendをインストール・使用しない |
| NumPy | `2.2.6` | `uv.lock`で固定 |
| ONNX Python | `1.19.0` | export検証用 |
| Gymnasium | `1.4.0` | `terminated` / `truncated`を厳密に分離 |
| FastAPI | `0.168.5` | Dashboard API |
| Chart.js | `4.5.1` | ローカル同梱。外部CDN依存禁止 |

すべての推移依存もロックファイルに固定する。上記の特定バージョンが実際の対象OSで解決できない場合、無断で別バージョンに置き換えない。失敗ログ、公式互換情報、代替候補、影響範囲を報告し、設計責任者の承認を得る。

### 1.2 Fabric Mod Tier

| Tier | Mod | 初期バージョン | 方針 |
|---|---|---|---|
| Tier 0 | EnvMod | project-owned | 必須 |
| Tier 1 | Lithium | `mc1.21.1-0.15.4-fabric` | 常時ON候補。Vanilla parity testが完全合格した後のみ有効化 |
| Tier 1 | FerriteCore | `7.0.3-fabric` | 常時ON候補。Vanilla parity testが完全合格した後のみ有効化 |
| Tier 2 | spark | compatible releaseを別途固定 | 計測時のみ。本番OFF |
| Tier 2 | C2ME | compatible releaseを別途固定 | pregen/実験時のみ。決定性テスト合格時のみ |
| Tier 2 | Krypton | compatible releaseを別途固定 | 任意。通常のローカル訓練では原則不要 |

- Fabric APIはEnvModの実行依存に加えない。
- PaperプラグインであるChunkyを本Mod構成に持ち込まない。チャンク事前生成はEnvMod内のテンプレート生成タスクか、検証済みFabric専用ツールで行う。
- Carpetは実行依存に含めない。必要な場合も外部の手動検証環境のみで利用し、M0/M1/M2/M3の本番構成には含めない。
- Modごとにjar SHA-256、配布元URL、ライセンス、対象MC、Loader、実測parity結果を `run_dir/template/mod-lock.json` に保存する。
- Lithium/FerriteCoreのON/OFFで同一seed・同一入力に対する観測hash列が一致しない場合、そのModを除外する。

### 1.3 ビルド・依存管理

- Java: Gradle Kotlin DSL、Gradle Wrapper、dependency locking、dependency verification metadataを使う。
- Python: `pyproject.toml` + `uv.lock`。`uv sync --frozen`で再現可能にする。
- Node: `package.json` + `package-lock.json`。`npm ci`を使用する。
- `versions.toml`または同等の一元管理ファイルを作り、バージョン重複定義を禁止。
- 起動時に全バージョン、OS、CPU、JVM flags、Mod hash、git commit hashを `sys_metrics.jsonl` とmanifestへ記録。

### 1.4 対象ハードウェア

- サブPC（常時トレーナー）: Intel Core i5-11400、6C/12T、RAM 32GB。
- メインPC: Ryzen 7 7800X3D。Dashboard閲覧、評価、または交代トレーナー。
- GPUはプロジェクト全体で不使用。PyTorch CPU、ONNX Runtime CPUのみ。
- Windows / Linux / macOSのベアメタルを対象とする。OS・CPUアーキテクチャごとにONNX Runtime native libraryの存在をM0で確認する。macOS arm64など公式Java CPU artifactで未確認の組み合わせは、動作確認済みと表示してはならない。

---

## 2. リポジトリ構成

```text
project-root/
├── PROJECT_SPEC.md
├── engine/                     # Gradle + EnvMod (Fabric Mod)
│   ├── build.gradle.kts
│   ├── settings.gradle.kts
│   ├── gradle.properties
│   └── src/main/
│       ├── java/.../envmod/
│       │   ├── bootstrap/       # Fabric entrypoint、config、version check
│       │   ├── platform/        # server boot、world、arena registry
│       │   ├── tick/            # lockstep tick gate、virtual clock
│       │   ├── env/             # ArenaEnv(step/reset)、ObsBuilder、ActionApplier、ActionMasker
│       │   ├── player/          # VirtualPlayer、NullConnection、packet bridge
│       │   ├── human/           # MotorLayer、HumanBot、input queue
│       │   ├── kit/             # YAML kit loader、kit state、kit hooks
│       │   ├── infer/           # OnnxPolicy、GRU hidden-state、hot swap、sampler
│       │   ├── ipc/             # rollout ring buffer、checkpoint event、control protocol
│       │   ├── perf/            # HardwareProbe、Calibration、Governor、metrics
│       │   └── mixin/           # exact 1.21.1 Yarn mixins only
│       └── resources/
│           ├── fabric.mod.json
│           ├── envmod.mixins.json
│           └── defaults/
├── trainer/                    # Python (uv)
│   ├── pyproject.toml
│   ├── uv.lock
│   └── src/trainer/            # ppo/grpo/model/rollout/league/elo/reward/export_onnx/resume/eval/analyze/dashboard
├── kits/                       # 9 kit YAML (4はUSER_DEFINITION_REQUIRED)
├── config/                     # global/observation/motor/ppo/league/reward/governor/dashboard YAML
├── runs/
├── scripts/                    # windows/linux/macos + sync_bundle.py
├── tests/                      # java / python / integration / fixtures
├── docs/                       # architecture/engine_audit/obs_schema/action_schema/reward_audit/benchmark_protocol/adr
├── package.json + package-lock.json
└── README.md
```

（詳細なファイル配置は本リポジトリの実ツリーを正とする。）

---

## 3. ゲームエンジン・サーバー・ワールド構成

### 3.1 バージョン固定

- Minecraft `1.21.1`のみ。Yarn `1.21.1+build.3`を使用。
- Minecraft内部クラス・メソッド・Mixin selectorは、固定Yarn javadocおよび実際に解決されたnamed/intermediary descriptorで照合する。
- `MinecraftServer#tick(BooleanSupplier)`、`ServerPlayNetworkHandler`の入力handler、1.21.1のpacket class等は、Javadocを参照しただけで実装完了とみなさない。ビルド・起動・統合テストまで行う。
- 対象Minecraft更新は禁止。更新は独立ADRと全面的なparity再実行を必要とする。

### 3.2 エフェメラルワールド

- M0〜M2: 1 arena = 1 server JVM = 1 worldを標準とする。
- 1 arenaは24〜48ブロック四方の方形。対角スポーン。voidなし。
- アリーナ変種: flat / hill / pillars / walls。seed指定可能。
- custom dimension typeの基準値: `min_y=0`, `height=64`。datapack/registry方式で構築し、実際のworld loadを確認する。
- Nether/Endは通常環境でロードしない。Crystal kitのEnd Crystalはarena内Vanilla Entityとして扱う。
- チャンクは起動前に生成し、実行中の予期しないchunk generationを避ける。
- 起動直後に保存を無効化し、world fileを不変テンプレートとして扱う（save-off相当）。
- Reset時は、arena block snapshot、players、inventory、effects、projectiles、entities、scheduled block/fluid ticks、arena-local random seed/state、kit state、scoreを復元する。
- RandomSource全体を安全に完全復元できると仮定しない。lockstep hashテストで決定性を示せない場合、環境単位の再起動/テンプレート再ロード方式へ切り替え、差分を報告する。

### 3.3 server.properties preset

```properties
online-mode=false
enforce-secure-profile=false
pvp=true
difficulty=normal
view-distance=3
simulation-distance=3
sync-chunk-writes=false
network-compression-threshold=-1
level-type=minecraft:flat
generate-structures=false
allow-nether=false
spawn-protection=0
spawn-monsters=false
spawn-animals=false
spawn-npcs=false
max-tick-time=-1
```

- ローカル専用の隔離訓練環境でのみ使用する。server.propertiesにない設定はYAMLまたはdatapackで管理する。

### 3.4 Gamerule preset

```text
randomTickSpeed=0
doMobSpawning=false
doDaylightCycle=false
doWeatherCycle=false
doFireTick=false
mobGriefing=false
doInsomnia=false
doPatrolSpawning=false
doTraderSpawning=false
doWardenSpawning=false
doTileDrops=false
doEntityDrops=false
keepInventory=true
doImmediateRespawn=true
announceAdvancements=false
sendCommandFeedback=false
logAdminCommands=false
spectatorsGenerateChunks=false
```

Minecraft 1.21.1で存在しないgamerule名や型があった場合、起動ログを確認して修正する。存在しない設定を黙って無視しない。

### 3.5 JVM preset

```text
-Xms768M
-Xmx768M
-XX:+UseZGC
-XX:+ZGenerational
-XX:+AlwaysPreTouch
-XX:MaxDirectMemorySize=256M
-XX:MaxMetaspaceSize=256M
```

- `-Xms=-Xmx=768M`のような誤った構文は使用しない。
- ZGCフラグが対象JDKで有効であることを起動ログで確認する。
- G1/Serialへの変更はCalibrationの測定根拠を伴うADRが必要。
- JVMごとのRSS、heap、metaspace、direct memory、GC pauseを計測する。

### 3.6 Tick driver / lockstep

- `/tick`コマンドに依存しない。
- EnvModのMixinで1.21.1のserver loop/tick境界を制御する。
- すべてのworld/entity操作はMinecraft server thread上で実行する。
- Hot path（tick / observation / inference / action apply）でのper-tick object allocationを禁止する。配列、feature buffer、mask buffer、scratch tensorを再利用し、GC pauseを計測する。
- `step(action)`はactionをqueueし、指定tick数だけ進め、完了後のobservation/reward/terminal状態を返す。
- tick gateはserver loopと競合する独自tickを二重実行してはならない。
- server tickを呼ぶ正確な注入点・descriptor・順序を `docs/engine_audit.md` に記録する。
- 同一seed＋同一入力系列でobservation hash列が一致する決定性テストを必須とする。

### 3.7 M3のarena packing

- M0〜M2は1 JVM = 1 arena。
- M3で2〜4 arena/JVMを試す場合、各arenaは同一ServerWorld内の完全に隔離された座標領域を使う。
- arenaごとの独立tick状態が証明できない場合は1 JVM = 1 arenaを維持する。

---

## 4. Player model / VirtualPlayer / Vanilla input path

### 4.1 VirtualPlayer

- 仮想プレイヤーはMinecraft 1.21.1の実プレイヤーEntity (`ServerPlayerEntity`) を基盤にする。
- `NullConnection`または同等の切断されない隔離接続オブジェクトを用意する。
- Botの入力は内部ダメージメソッドや直接のinventory mutationで戦闘結果を作らず、通常のserver-side packet handler/interaction pathを通す。
- `PlayerInputC2SPacket`、`PlayerActionC2SPacket`、`PlayerInteractBlockC2SPacket`、`PlayerInteractEntityC2SPacket`等の実在・構築方法・handler経路をJavadocと実装で確認する。
- `ServerPlayNetworkHandler#onPlayerInput` / `onPlayerAction`等の実際の処理を使えるかをM0 spikeで確認する。Fake playerに必要なNetworkHandlerが構築できず、通常入力処理経路を通せない場合はM1へ進まずに停止し、代替設計を報告する。
- 攻撃、damage、cooldown、knockback、critical、crystal explosionはVanillaの処理結果を使用する。

### 4.2 HumanBot

- 同じVirtualPlayer、同じMotor Layer、同じ入力経路を使用する。
- 4プロファイル: `aggressive`, `passive`, `jitter`, `turtle`。
- 各profileのルール、乱数seed、反応時間、操作頻度は設定ファイルで固定する。
- HumanBotはベースライン対戦相手であり、実際の人間データと混同しない。

---

## 5. Observation schema

### 5.1 固定入力契約

- `obs`: `float32[450]`（将来schema変更時はversion bump）
- `kit_id`: `int64`（0〜8）として別入力し、学習可能Embeddingへ渡す。
- `hidden_in`: `float32[1,1,128]`（GRU）
- `action_mask`: categorical headsごとのboolean mask。学習・Java推論で同一mask semantics。
- Obs normalizationはtrainer側で統計を学習し、export時にONNX graph内へ焼き込む。元統計は `obs_norm.npz` にも保存。

### 5.2 Observation memory layout

`obs_layout.json`を唯一のfeature offset定義とする。総計450 float。

| Block | Offset | Capacity | 内容 |
|---|---:|---:|---|
| Self | 0 | 128 | 自分の状態 |
| Enemy | 128 | 64 | 可視敵・last seen・可視フラグ |
| Terrain | 192 | 128 | 自己周辺地形 |
| Projectile | 320 | 32 | 可視投射物 最大4個 |
| Game | 352 | 16 | episode進行・arena・kit関連補助値 |
| Crosshair | 368 | 32 | crosshair情報 |
| Reserved | 400 | 50 | 将来拡張。M3まで原則ゼロ |

実際のfeature名、dtype、offset、scale、missing-value表現をM1までに `docs/obs_schema.md` と `obs_layout.json` で確定する。容量超過やoffset重複は起動時エラー。

### 5.3 Self block

- HP、food、position、velocity。
- yaw/pitchをsin/cosで表現。
- on-ground、submerged、水中状態、sprint、fall distance。
- own attack cooldown fill ratio。
- status effectsのbitsetと残tick。
- armor points。
- main hand、offhand、hotbar 1〜9のitem class one-hot/embedding用ID。
- selected hotbar slot。
- fire ticks。

### 5.4 Enemy block

- 可視時: 相対position、velocity、distance、angle difference、on-ground、sprint、held item class、防御状態、最後の被弾からのtick、観測可能な攻撃準備推定値。
- 非可視時: current enemy stateを0、visible flag=0、last-seen world positionを相対位置で、経過tickをlog1pで。
- 敵の現在HPは`enemy_hp_direct`が有効かつ可視の場合だけ直接値を渡す。非可視時の現在HPを読まない。
- 敵の攻撃チャージ率をサーバー内部の隠しcooldown値から直接読むことは禁止。可視のswing/action observationから推定、またはmissing mask。

### 5.5 Terrain block

- 7×7 relative height: 49。
- 3×3×3 coarse occupancy: 27。
- downward ray: 1。
- horizontal obstacle rays: 8。
- 残りreserved。地形queryは自己周辺の固定範囲だけ。

### 5.6 Projectile block

- 可視projectile最大4個。1個あたりrelative position + velocity等の固定feature。FOV/LOS適用。未使用slotは0とmask。

### 5.7 Game block

- episode elapsed fraction、current episode limit fraction、arena type ID。kit IDは別embeddingが主入力。

### 5.8 Crosshair block

- crosshair先のblock face ID、entity type、hit distance、bow charge fraction、placement availability、target/block/entity present masks。

### 5.9 FOV / LOS

- 水平FOVと垂直FOVは `observation.yaml` で固定。初期値 horizontal 110° / vertical 70°。変更時はschema config hashに記録。
- eye positionから敵AABB中心へのVanilla raycastでLOS判定。solid blockで遮られたら非可視。
- すべての観測テストでwallhackなしを確認する。

---

## 6. Action space / Policy output / Motor Layer

### 6.1 Action heads

| Head | Values |
|---|---|
| move_x | `{none, A, D}` |
| move_z | `{none, W, S}` |
| jump | `{0,1}` |
| LMB | `{0,1}` |
| RMB | `{0,1}` |
| hotbar | `{no_change, slot1..slot9}` |
| F | `{0,1}` |
| E | `{0,1}` |
| inventory_op | `{none, move, swap, drop}` |
| inventory_source_slot | screen-handler logical slot ID |
| inventory_target_slot | screen-handler logical slot ID |
| mouse_yaw | tanh-squashed Gaussian Δyaw |
| mouse_pitch | tanh-squashed Gaussian Δpitch |

- inventory slot IDは1.21.1のPlayerScreenHandler実装で確認し、論理slotと実slotのmappingを `action_schema.json` に固定する。
- LMBはcooldown未充填でも入力自体は有効なので、cooldownだけを理由にAction Maskで禁止しない。
- 壁に向かう移動など、入力は有効だが結果が進まない操作をmaskしない。
- Action Maskは構造上実行不能なinventory operation等に限定する。mask semanticsはPython/Javaでbit-exactに一致させる。

### 6.2 ONNX policy contract

- Inputs: `obs[1,1,450]`, `kit_id[1]`, `hidden_in[1,1,128]`。
- Outputs: 各categorical head logits、mouse yaw/pitch mean、log_std、critic value、`hidden_out[1,1,128]`。
- ONNXは乱数samplingを行わず、Java側samplerがaction mask適用後に分布からsampleする。Python trainerとJava samplerのlog-probability計算一致テストを行う。
- deterministic evaluationではargmax/mean actionを使用。学習・自己対戦ではseed管理したstochastic policy。
- ONNX opset 17。metadataにschema version、kit vocabulary hash、action schema hash、obs layout hash、export commit。

### 6.3 Motor Layer

- reaction delay: 対数正規分布、中央値180 ms、truncate [120,320] ms。
- 被弾/攻撃イベント直後のdelay scaleは0.6倍。min/max clamp後の値をログに残す。
- yaw angular velocity上限600°/s、pitch 350°/s。
- mouse smoothing alpha=0.35、Gaussian jitter sigma=0.6°。
- tracking中のmicro-saccade: Poisson rate約1/s、±0.3° burst。
- 30°超のflick後、2〜4 tick後にgain=0.7の相関補正サブムーブ。
- click interval minimum 3 virtual ticks + jitter、CPS上限12。3〜6連発burstと200〜500 ms休止のcluster分布。
- inventory open/close cost 2 ticks、minimum open 6 ticks、1 operation/tick。
- W連続10 tick以上でsprint inputを有効化。
- yaw/pitch等はvirtual tick timeに基づいて進める。実時間sleepで学習速度を制限しない。
- 反応遅延・クリック・角速度の分布テストを行う。

Human-Likeness指標は隔離環境における入力モデルの統計評価である。アンチチート回避・検出回避・公開サーバー向け擬装機能は作らない。

---

## 7. Kit system（9 slots）

### 7.1 共通仕様

- Kit定義は `kits/*.yaml` のデータ駆動方式。
- `items`, `regen`, `arena_types`, `special_rules`, `enemy_hp_direct`, `reward_scale`, `observation_overrides`, `action_mask_overrides` をschema化する。
- Kit embeddingは9 ID分。
- 1 horizon = 1 kit。horizon境界でkitをローテーション。切替時はGRU state reset可。切替ログを残す。
- Elo、snapshot pool、評価、reward annealはkitごとに独立。
- 直近1000 duelでkit Aの勝率が基準比5 percentage points以上悪化したら同条件で再評価。統計的に持続する場合はkit別head/分離を提案しdashboardへ表示。

### 7.2 既知キット

1. **sword**: Vanilla 1.21.1 sword PvP。M1の初期kit。
2. **axe**: Vanilla 1.21.1 axe PvP。M2に追加。`enemy_hp_direct=false`。
3. **uhc**: bow charge、golden apple（gapple）を設定で有効化、natural regeneration無効。Fishing rodはoptional。
4. **crystal**: End Crystalの設置・起爆、爆発ダメージと自傷、Ender Pearl。設置・爆発・ダメージ計算はVanilla Entity/Explosion path。
5. **mace**: 1.21.1のMace落下ボーナスとWind Charge。ダメージ・落下判定はVanilla path。

### 7.3 未提示の4キット

- `kit_06`〜`kit_09`は予約slot。
- 定義がユーザーから提示されるまで推測して作らない。
- YAMLは`enabled: false`, `status: USER_DEFINITION_REQUIRED`で置く。
- **M3全9キットACは4キットの定義が届くまでBLOCKED**。

### 7.4 キット切替カリキュラム

- 初期training order: sword → axe → uhc → crystal → mace → kit_06 → kit_07 → kit_08 → kit_09。
- 未定義kitはskipし、その理由を記録。すべて定義されたらhorizon単位でrotate。

---

## 8. Episode semantics / Reward

### 8.1 Episode end

- **死亡と時間切れはterminated=true**。時間切れは引き分けで terminal reward 0、ブートストラップしない。
- 技術的な打ち切りだけ `truncated=true` とし、価値でブートストラップする。
- 初期episode limitは120秒=2400 virtual ticks。
- kit別HumanBot勝率が50%へ到達したら、gate後に600秒=12000 virtual ticksへ延長。

### 8.2 Time-limit bootstrap（最優先）

- death / timeout / double-KO terminal: bootstrapしない。時間切れはタスクの一部なので残り時間を観測に入れる。
- 技術的 truncation だけ final observation `s_T` と final GRU hidden stateで `V(s_T)` bootstrap。
- vector env auto-reset時は新episode observationと旧episode final observationを混同しない（Gymnasium `final_observation`）。
- timeoutは`terminated=true, truncated=false`。新episode開始時はGRU state reset。
- timeout直前/直後のvalue continuity unit testを必須とする。

### 8.3 Reward formula

```text
r_t = terminal_reward
    + [gamma * Phi(s_{t+1}) - Phi(s_t)]
    + alpha * 0.5 * (dealt - 0.8 * taken) / 20

Phi(s) = 0.5 * (hp_self - hp_opp) / 20
Phi(terminal) = 0
```

- terminal: win `+1`, loss `-1`。timeout / double-KO は `0` で終端し、bootstrapしない。
- 密報酬はHP差のPBRS。距離・生存・毎tick加点は使わない。
- 探索ダメージ項の alpha は、直近ではなく累積で 5000 戦以上かつ KO率 0.30 以上になってから 5000 万 step かけて 0.1 まで下げる。
- dealt / taken は戦闘前後の実HP減少。
- reward components（term / pbrs / explore / total）を個別JSONLへ保存。

### 8.4 Reward hacking monitor

- kit別rolling window: 直近500 duels。
- shaping reward平均上昇 × 勝率横ばい（改善1pp未満）で警報候補。
- 連続2windowで `k_kit *= 0.7` 自動適用し、前後値・window統計・reasonをログ/dashboardへ記録。
- M3では報酬ハッキング警報未解決数0を要求。

---

## 9. PPO / GRU / ONNX training

### 9.1 Model architecture

- observation 450 float32。kit embedding 16 dims。
- encoder: Linear(466→256) + LayerNorm + Tanh。
- recurrent core: GRU hidden 128, one layer。
- Actor: multi-head categorical logits + two continuous Gaussian heads。Critic: scalar value。
- orthogonal init、出力層gainはheadごと。幅変更はADR。

### 9.2 PPO initial hyperparameters

| Parameter | Initial value |
|---|---:|
| gamma | 0.997 |
| GAE lambda | 0.95 |
| policy clip | 0.2 |
| value clip | 0.2 |
| entropy coefficient | 0.01 → 0.002 cosine schedule |
| learning rate | 5e-4 → cosine schedule |
| epochs | 3 |
| rollout horizon | 256 virtual ticks / env |
| target minibatch | 4096 transitions |
| recurrent chunk length | 64 steps |
| grad norm clip | 0.5 |
| GRU hidden size | 128 |

### 9.3 Recurrent batching

- rollout tensor `[T=256, N_envs, ...]`。episode boundaryとterminated/truncated flagsを明確に保持。
- BPTT chunk length=64。chunk開始時のGRU hidden stateを保存。chunk内は時系列順序維持。
- minibatch target 4096 transitions。満たない場合は実在sample全使用 + batch size実績log。
- hidden stateはhorizon境界で保存/継続、terminal reset、kit rotation reset可。checkpoint test対象。
- old log-prob/value/advantage/return/maskは同じrolloutから生成。

### 9.4 PPO stability monitors

- `approx_kl, clip_fraction, policy_loss, value_loss, entropy, explained_variance, grad norm` を記録。
- entropy floor監視: 閾値未満 or 500 updatesで50%低下 → `ent_coef *= 1.5`（上限3倍）、自動調整をログ化。
- GRPOはoptional research、ACには含めない。

### 9.5 ONNX export / inference parity

- opset17 export、normalization fold、`obs_norm.npz` 別保存。
- input/output names・shape・dtype固定、`model_metadata.json` へ記録。
- Python eager vs ONNX Runtime Java parity: `atol=1e-5, rtol=1e-4`（実測で調整時は理由記録）。
- Hot swapはtick境界でatomic。非互換schema/modelではhidden reset。
- ONNX Runtime sessionはCPU EPのみ、`intra_op_num_threads=1, inter_op_num_threads=1`。

---

## 10. Self-play league / Elo / Exploiter

### 10.1 Opponent pool

- 100 PPO updatesごとにsnapshot追加。pool capacity初期16。
- 対戦相手選択: 現行policy 50%、snapshot 50%（Elo近接重みでsample）。
- snapshotはimmutable checkpoint。kit別pool維持。
- exploiter slot常設1。現行方策に対して通常PPOで学習、ratingはmain poolと別管理。

### 10.2 Elo

- 初期1200、K=32。kit別・profile/arena条件別に結果と試合数を保存。
- timeoutはtruncated（reward 0）。評価用Eloではtimeoutを0.5 score + 別カウンタで報告。

### 10.3 Non-transitivity

- pool内round-robin win matrixから循環3項目率を計算。rate >0.4でcapacity 16→24。
- 勝利行列、循環率、capacity変更理由をDashboardに表示。

---

## 11. Performance / HardwareProbe / Governor

### 11.1 Startup calibration

単一JVM・単一arena・2000 tick benchmarkで以下を計測:

- tick p50/p99、observation construction time、ONNX inference time、action sampling + Motor apply time
- full decision latency mean/p50/p99、RSS、heap、GC pause、startup time、CPU usage、effective virtual TPS

### 11.2 Governor objective

`(JVM count × arenas per JVM) × effective virtual TPS` を最大化。制約:

- total CPU ≤80%、mean full decision latency ≤0.3 ms目標、tick p99 ≤5 ms
- heap ≤70%、ΣRSS ≤28 GB、GC pause p99 ≤2 ms、dropped/duplicated tickなし

### 11.3 M0 speed arithmetic

60 virtual seconds = 1200 virtual ticks。<10 real secondsには >120 virtual TPS が必要。calibration探索範囲は **20〜200 virtual TPS**。制約下で>120 TPSが不達なら M0 AC FAIL と制限要因を報告する（PASS偽装禁止）。

### 11.4 Runtime governor

- p99 tickとGCを常時監視。超過時は段階的に負荷低減（cadence, arenas/JVM, JVM count, TPS）。
- CPU <60% 60秒継続で一段階増加。JVM数・packing変更はhorizon境界のみ。
- CPU affinity pinningは設定可能（全プロセス同一core禁止）。
- env無応答5秒でJVM終了→テンプレートから再起動→watchdog記録→割当再開。

---

## 12. run_dir, checkpoint, resume, sync

### 12.1 Layout

```text
run_dir/
├── config.yaml
├── schema/                # obs_layout.json, action_schema.json, kit_vocabulary.json, model_metadata.json
├── policy/step_X/         # policy.onnx, optimizer.pt, trainer_state.pt, obs_norm.npz, rng_state.json, manifest.json
├── league/                # elo.json, opponent_pool.json, snapshots/
├── buffer/recent/
├── template/              # server.properties, world/, datapack/, mod-lock.json, jvm-args.txt
├── logs/
├── train_metrics.jsonl
├── eval_metrics.jsonl
├── sys_metrics.jsonl
├── replays/*.json.gz
├── sync/latest/
└── RESUME.md
```

### 12.2 Portability rules

- 全成果物はrun_dir相対パス。絶対パス埋め込み禁止。
- `config.yaml` に `schema_version` と `min_reader_version`。mismatchは明示エラー。
- Python/NumPy/Torch/Java RNG、env seeds、GRU hidden、kit scheduler、episode states、league/Elo、optimizer、counterを保存。
- `train resume` は新PCでHardwareProbe/Calibrationを再実行し、既存logical runを継続。calibration履歴は追記のみ。

### 12.3 Atomic checkpoint

1. `step_X.tmp/` に書く → 2. fsync → 3. SHA-256 manifest → 4. rename → 5. `latest` ポインタ更新 → 6. git/config/schema/model hash追加。
電断・kill時も前checkpoint有効または検知可能な無効tmpのみ。silent corruption禁止。

### 12.4 Auto-resume / forever

- `train start/resume/--forever`。予期しないプロセス死でrestart→latest有効checkpointからresume。
- Windows schtasks / WinSW、Linux systemd、macOS launchd。restart backoff + fatal-stop閾値。

### 12.5 Sync bundle

30分ごとに `sync/latest/`（policy.onnx, elo.json, metrics summary, RESUME.md）。temp+rename + SHA-256 manifest。

---

## 13. Dashboard

### 13.1 Implementation

- FastAPI + Uvicorn、JSONL tail、no DB、refresh 1秒、単一HTML + ローカルChart.js 4.5.1（CDN禁止）。
- bind 127.0.0.1 既定。`--host 0.0.0.0` は `--token` 必須、tokenはログ禁止。READMEにfirewall注意。

### 13.2 Panels

Runtime / Training / Evaluation / Action / Replay / Health / Kit tabs / Reward health / Self-play health / HumanBot profile matrix / Engine audit の11系統（§13.2 詳細は dashboard.yaml）。

---

## 14. Testing / Acceptance protocol

### 14.1 Unit tests

- Observation offsets/shape/finite/masks、FOV/LOS gate（wallhackなし）、Action mask Python/Java一致、cooldown中LMB合法、Motor角速度・クリック、inventory slot mapping、reward components、terminal/truncated、time-limit bootstrap、GRU chunk順序/reset/checkpoint hidden復元、ONNX vs Python parity、deterministic RNG replay、checkpoint save/load logits一致、atomic checkpoint kill test。

### 14.2 Engine / parity tests

- Fake player構築と通常入力経路、sword/axe damage/cooldown/critical/knockback parity（実クライアント記録と突合）、UHC bow/gapple/natural regen、crystal設置・起爆・爆発・自傷・pearl、mace smash/fall/wind charge、Lithium/FerriteCore ON/OFF観測hash parity、同seed+同入力lockstep hash一致、reset冪等。

### 14.3 Performance tests

- thought latency mean ≤0.3 ms（p50/p99も報告）、tick p99 ≤5 ms、heap ≤70%、CPU ≤80%、ΣRSS ≤28 GB、GC p99 ≤2 ms。
- M0軽量baseline: startup ≤10s、idle CPU ≤2%/JVM、arena tick p99 ≤5ms、RSS ≤1GB/JVM、GC p99 ≤2ms（30分）。1GB不達ならRSS内訳を報告して停止（環境調整での偽装禁止）。

### 14.4 Motor distribution tests

- reaction delay分布、click interval/burst分布、yaw/pitch速度上限、KS test（サンプル数とp値を報告）。

### 14.5 Reliability tests

- `--forever` 強制kill→watchdog restart→resume、checkpoint書込中kill→前checkpoint有効、新PC resume、24時間soak。

---

## 15. Milestones and Acceptance Criteria

（§16 の報告フォーマットで、コマンド・ログ・テスト・manifest・ACチェックリストを添付しないと完了とみなさない。）

### M0 — Skeleton and performance spike

AC:
1. 正確なバージョンが解決し `./gradlew build` 合格
2. Fabric server + EnvMod が Minecraft 1.21.1 で起動
3. VirtualPlayer構築と movement/input packet handler path の実証（combat内部ショートカットなし）
4. 単一arena 1200 virtual ticks <10 real seconds（>120 virtual TPS）。不達なら実測付きでFAIL
5. Hardware report 出力
6. ブラウザでruntime dashboard panel 表示
7. 同seed+同入力で観測hash系列一致
8. §14.3 軽量baseline達成、または正確な失敗記録（M0未完了のまま）

### M1 — Environment and sword kit

AC:
1. HumanBot vs HumanBot 連続duelでserver破損なし
2. Observation/action mask/Motor/reset/replay unit tests 全緑
3. 1 tick processing ≤0.5 ms平均（p50/p99報告）
4. sword Vanilla combat parity pass

### M2 — PPO end-to-end, sword + axe

AC:
1. sword HumanBot勝率 >60%（事前登録プロトコル）
2. axe HumanBot勝率 >60%（同条件）
3. 試行回数と信頼区間の報告
4. Java full-thought latency mean ≤0.3 ms 実測報告
5. 異config resume成功（schema破損なし）
6. dashboardにLR/reward曲線表示
7. Time-limit bootstrap unit + integration pass
8. ONNX export/import + deterministic logits parity pass

### M3 — Multi-kit, league, Governor, operations

M3冒頭に engine capability audit（`docs/engine_audit.md`）。

AC:
1. 全9 kit有効 + engine audit + parity pass（4キット定義はユーザー提供が前提）
2. 全9 kit × 4 HumanBot profile 勝率 >50%（試合数・信頼区間付き）
3. HumanBot profile × kit matrix提供
4. 人間入力実データとの比較（データなしは AC blocked と明示）
5. Shaping reward hack alert unresolved = 0
6. Exploiter active + 別rating
7. 循環率 <0.4（達成不可なら調整と報告、値の偽装禁止）
8. Kill→自動resume統合テストpass
9. 24/7 soak pass
10. run_dir cross-PC移行手順の文書化とテスト
11. Dashboard全パネル表示

`BLOCKED_BY_USER_INPUT` は明示的に報告する。

---

## 16. Work style for implementation agent

1. 編集前に本書を全読
2. 各milestone冒頭で §0 再確認
3. コードを書く前にリポジトリと実バージョンを確認
4. 現在のmilestoneに必要な最小の縦スライスを実装
5. 関連unit/integration/benchmarkを実行
6. 正確なコマンド・exit code・stdout/stderr・metric files・test summaryを添付
7. 全AC項目と結果を照合
8. AC失敗なら進まず修正または最小再現失敗を報告
9. テスト証跡なしに「working/compatible/fast/deterministic/complete」と書かない
10. 仕様を黙って変更しない。ADR（理由・証拠・影響・移行・テスト）を提出し承認を待つ
11. キット定義を推測しない。無効のままにして正確なデータを要求
12. Vanilla戦闘を独自ダメージ数式や直接攻撃API呼び出しで置き換えない

### Required milestone report format

```text
Milestone: Mx
Commit:
Environment:
Frozen versions:
Implemented:
Commands executed:
Tests passed / failed:
Benchmarks:
Acceptance Criteria:
  AC-1 PASS/FAIL + artifact path
  ...
Known blockers:
Spec deviations (must be none unless approved ADR):
Next permitted milestone: Mx+1 / STOP
```

---

## 17. Research references

- PPO: https://arxiv.org/abs/1707.06347
- GAE: https://arxiv.org/abs/1506.02438
- StarCraft II self-play: https://www.nature.com/articles/s41586-019-1724-z
- Dota 2: https://arxiv.org/abs/1912.06680
- Procgen benchmark: https://proceedings.mlr.press/v119/cobbe20a.html
- RL That Matters: https://arxiv.org/abs/1709.06560
- Statistical Precipice: https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html
- Project Malmo: https://ijcai.org/proceedings/2016/643
- MineRL: https://minerl.io/ / https://arxiv.org/abs/1907.13440
- Fabric mappings migration: https://docs.fabricmc.net/develop/porting/mappings/
- Yarn 1.21.1: https://maven.fabricmc.net/net/fabricmc/yarn/1.21.1+build.3/
- ONNX Runtime Java: https://onnxruntime.ai/docs/get-started/with-java.html
- ONNX Runtime compatibility: https://onnxruntime.ai/docs/reference/compatibility
- Gymnasium API: https://gymnasium.farama.org/api/env/
- Gradle 9.2.1: https://docs.gradle.org/9.2.1/release-notes.html
- Python 3.11.18: https://www.python.org/downloads/release/python-31118/

`arXiv:2210.01241` はNLP向けRLレビューであり、GRU-PPOの実装リファレンスとしては引用しない。

---

## 18. Final definition of done

- M0〜M3の全AC合格
- 9キット全定義の提供とテスト
- Vanilla parity / determinism / ONNX parity / time-limit bootstrap / resume / performance / dashboard テストのアーカイブ
- run_dirの別PC移行とresume成功
- 未解決のreward-hacking警報ゼロ
- 実装レポートは再現可能な証跡ベース

**登録済みbenchmarkと再現可能な評価証拠なしに「strongest」「human-level」と記述しない。**

