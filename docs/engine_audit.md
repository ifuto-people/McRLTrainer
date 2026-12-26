# Engine Audit — Minecraft 1.21.1 (Yarn 1.21.1+build.3)

検証日: 2026-12-27 / Loom 1.14.9 / Gradle 9.2.1 / JDK 21 (Temurin 21.0.12.101)

検証方法: Loomが解決したYarn名前空間jarに対し `javap` で実際のdescriptorを確認
(jar: `minecraftMaven/net/minecraft/minecraft-merged/1.21.1-net.fabricmc.yarn.1_21_1.1.21.1+build.3-v2`)。

## Verified descriptors (M0 spike)

| Purpose | Yarn 1.21.1 signature (verified) |
|---|---|
| Server play handler | `net.minecraft.server.network.ServerPlayNetworkHandler extends ServerCommonNetworkHandler implements ServerPlayPacketListener, TickablePacketListener` |
| Handler ctor | `ServerPlayNetworkHandler(MinecraftServer, ClientConnection, ServerPlayerEntity, ConnectedClientData)` |
| Movement input packet | `PlayerInputC2SPacket(float sideways, float forward, boolean jumping, boolean sneaking)` |
| Handler input method | `public void onPlayerInput(PlayerInputC2SPacket)` → `player.updateInput(FFZZ)` |
| Interact/attack packet | `PlayerInteractEntityC2SPacket` — static `attack(Entity, boolean)`, `interact(Entity, boolean, Hand)`, `interactAt(Entity, boolean, Hand, Vec3d)` |
| Handler interact method | `public void onPlayerInteractEntity(PlayerInteractEntityC2SPacket)` — gate: `player.canInteractWithEntityIn(box, 1.0)` |
| Connection ctor | `ClientConnection(NetworkSide)` |
| Client data | `ConnectedClientData.createDefault(GameProfile, boolean)` |
| Player ctor | `ServerPlayerEntity(MinecraftServer, ServerWorld, GameProfile, SyncedClientOptions)` |
| Join path | `PlayerManager.onPlayerConnect(ClientConnection, ServerPlayerEntity, ConnectedClientData)` → 末尾 `player.onSpawn()` |
| Client options | `SyncedClientOptions`（`createDefault` 利用） |
| Attack chain (verified by trace mixin) | `onPlayerInteractEntity` → `PlayerEntity.attack(Entity)` → `target.damage(DamageSource, float)`（`LivingEntity.damage(DamageSource, float)`、**worldは引数に取らない**） |

## Verified gotcha: join invulnerability

`ServerPlayerEntity` ctor sets `joinInvulnerabilityTicks = 60`（減算は `tick()` 内）。
この間 `ServerPlayerEntity.damage` が無音で false を返す。
EnvModはスポーン直後にこのフィールドを0へセットする（access widener）。
これは「接続して落ち着いた状態」の再現であり、戦闘解決はバニラのまま。

## Spike result (2026-12-27)

`/envmod demo 200`: 2 virtual players join via `onPlayerConnect`, attack via
`PlayerInteractEntityC2SPacket.attack` → vanilla `PlayerEntity.attack` →
`damage` result=true, hp 20.0→19.792, hurtTime=10。戦闘解決はすべてバニラ1.21.1コード。

## Tick gate (status: planned M0/M1)

- 注入点: `MinecraftServer#tick(BooleanSupplier)` のTAILにMixinで観測済み（tick境界フック実績あり）。
- lockstep gate はこのboundaryでpark/resumeする。`/tick` 非依存。
- 実装時のexact descriptorを本ファイルへ追記。

## Open items

- [ ] 長時間runで仮想プレイヤーが通常tickされる状態での装備attribute更新確認
- [ ] Lithium/FerriteCore parity (M1後半)
- [ ] crystal/mace/uhc hook の棚卸し (M3冒頭)
