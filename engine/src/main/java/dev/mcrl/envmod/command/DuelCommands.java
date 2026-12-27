package dev.mcrl.envmod.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.player.VirtualPlayer;
import dev.mcrl.envmod.tick.TickGate;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Vec3d;
import net.minecraft.entity.player.PlayerEntity;
import dev.mcrl.envmod.env.ReplayRecorder;
import dev.mcrl.envmod.env.ObsHasher;
import dev.mcrl.envmod.env.ArenaEnv;
import dev.mcrl.envmod.human.MotorLayer;

import java.nio.file.Path;

/**
 * {@code /envmod duel <ticks>}: 2仮想プレイヤーが Sword kit で武装し、
 * 攻撃はバニラのパケット経路（PlayerInteractEntityC2SPacket）で解決する。
 * 移動は仮想プレイヤー（クライアントなし）のため直接 velocity を設定（バニラ travel physics を利用）。
 * 1回戦は .mcpr リプレイに保存（tick20 判定）。
 */
public final class DuelCommands {

    private DuelCommands() {
    }

    public static void register(CommandDispatcher<ServerCommandSource> dispatcher) {
        dispatcher.register(CommandManager.literal("envmod")
            .requires(source -> source.hasPermissionLevel(2))
            .then(CommandManager.literal("duel")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(20, 24000))
                    .executes(context -> runDuel(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks"))))));
    }

    private static int runDuel(ServerCommandSource source, int maxTicks) {
        ServerWorld world = source.getServer().getOverworld();
        if (world == null) {
            source.sendError(Text.literal("overworld missing"));
            return 0;
        }

        VirtualPlayer a = VirtualPlayer.create(source.getServer(), world, "AgentA");
        VirtualPlayer b = VirtualPlayer.create(source.getServer(), world, "AgentB");
        dev.mcrl.envmod.kit.SwordKit.equip(a.player());
        dev.mcrl.envmod.kit.SwordKit.equip(b.player());
        a.player().refreshPositionAndAngles(0.5, 4.0, 2.5, -90.0f, 0.0f);
        b.player().refreshPositionAndAngles(4.5, 4.0, 2.5, 90.0f, 0.0f);
        a.handler().requestTeleport(0.5, 4.0, 2.5, -90.0f, 0.0f);
        b.handler().requestTeleport(4.5, 4.0, 2.5, 90.0f, 0.0f);
        a.handler().syncWithPlayerPosition();
        b.handler().syncWithPlayerPosition();
        a.player().joinInvulnerabilityTicks = 0;
        b.player().joinInvulnerabilityTicks = 0;
        a.player().random = net.minecraft.util.math.random.Random.create(0xA11CE);
        b.player().random = net.minecraft.util.math.random.Random.create(0xB0B5E);

        BlockPos regionMin = new BlockPos(-8, 0, -8);
        BlockPos regionMax = new BlockPos(16, 16, 16);
        var snapshot = dev.mcrl.envmod.platform.ArenaSnapshot.capture(world, regionMin, regionMax);
        ArenaEnv env = new ArenaEnv(world, ArenaEnv.ArenaType.FLAT, snapshot,
            new BlockPos(1, 4, 3), new BlockPos(3, 4, 3), a, b);

        ReplayRecorder replay = new ReplayRecorder(System.currentTimeMillis() % 100000, "sword", "flat");
        replay.addPlayer(a);
        replay.addPlayer(b);

        MotorLayer motorA = new MotorLayer();
        MotorLayer motorB = new MotorLayer();
        long[] tickCount = {0};
        java.util.Random inputs = new java.util.Random(42);

        EnvModServerEntrypoint.LOGGER.info("[EnvMod] duel start: maxTicks={} snapshot={} blocks",
            maxTicks, snapshot.size());

        TickGate.setPerTickTask(() -> {
            // ── aim: face target (MotorLayer applies jitter, then faceTowards corrects) ──
            double dyA = (inputs.nextDouble() - 0.5) * 6.0;
            double dpA = (inputs.nextDouble() - 0.5) * 3.0;
            double dyB = (inputs.nextDouble() - 0.5) * 6.0;
            double dpB = (inputs.nextDouble() - 0.5) * 3.0;
            motorA.applyMouse(a.player(), dyA, dpA);
            motorB.applyMouse(b.player(), dyB, dpB);
            faceTowards(a.player(), b.player());
            faceTowards(b.player(), a.player());

            // ── movement: virtual players (no client) use direct position update ──
            // Vanilla move() handles collision detection and gravity. Combat still
            // goes through the packet path (PlayerInteractEntityC2SPacket).
            Vec3d aPos = a.player().getPos();
            Vec3d bPos = b.player().getPos();
            Vec3d aToB = bPos.subtract(aPos);
            Vec3d bToA = aPos.subtract(bPos);

            double distSq = aPos.squaredDistanceTo(bPos);
            double speed = 0.08; // vanilla walking speed per tick
            if (distSq > 1.5 * 1.5) {
                Vec3d dirA = aToB.normalize().multiply(speed);
                Vec3d dirB = bToA.normalize().multiply(speed);
                a.player().move(net.minecraft.entity.MovementType.SELF, dirA);
                b.player().move(net.minecraft.entity.MovementType.SELF, dirB);
            }

            // ── attack: vanilla PlayerInteractEntityC2SPacket (spec §0.2-8) ──
            if (distSq < 9.0 && tickCount[0] % 16 == 0) {
                a.attack(b.player(), false);
            }
            if (distSq < 9.0 && tickCount[0] % 16 == 8) {
                b.attack(a.player(), false);
            }

            // ── capture replay + log ──
            replay.capture(tickCount[0], env.players(),
                new String[]{"fwd", "fwd"});
            tickCount[0]++;

            if (tickCount[0] % 200 == 0) {
                EnvModServerEntrypoint.LOGGER.info("[EnvMod] duel t={} A hp={} B hp={} dist={} A@{}",
                    tickCount[0],
                    String.format(java.util.Locale.ROOT, "%.1f", a.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", b.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.2f", Math.sqrt(distSq)),
                    a.player().getBlockPos());
            }

            boolean done = tickCount[0] >= maxTicks
                || a.player().getHealth() <= 0.0f || b.player().getHealth() <= 0.0f;
            if (done) {
                TickGate.setPerTickTask(null);
                TickGate.setUnthrottled(false);
                Path replayPath = replay.save(Path.of("."));
                String winner = a.player().getHealth() <= 0.0f ? "B"
                    : b.player().getHealth() <= 0.0f ? "A" : "none";
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] duel done: t={} winner={} A hp={} B hp={} replay={} ({} frames, tick20)",
                    tickCount[0], winner,
                    String.format(java.util.Locale.ROOT, "%.1f", a.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", b.player().getHealth()),
                    replayPath != null ? replayPath.getFileName() : "FAILED",
                    replay.frameCount());
            }
        });
        TickGate.setUnthrottled(true);
        return 1;
    }

    private static void faceTowards(PlayerEntity self, PlayerEntity target) {
        Vec3d diff = target.getEyePos().subtract(self.getEyePos());
        float yaw = (float) Math.toDegrees(Math.atan2(-diff.x, diff.z));
        float pitch = (float) Math.toDegrees(-Math.atan2(diff.y, Math.sqrt(diff.x * diff.x + diff.z * diff.z)));
        self.setYaw(yaw);
        self.setPitch(Math.max(-90.0f, Math.min(90.0f, pitch)));
    }
}
