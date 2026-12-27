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
 * バニラの入力経路のみで戦闘する。1回戦は .mcpr リプレイに保存される。
 * tick20 判定（20 TPS playback）でリプレイ再生する。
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

        // ── env setup ──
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

        // ── replay (first match is always recorded, .mcpr tick20) ──
        ReplayRecorder replay = new ReplayRecorder(System.currentTimeMillis() % 100000, "sword", "flat");
        replay.addPlayer(a);
        replay.addPlayer(b);

        // ── motor layers + obs hasher ──
        MotorLayer motorA = new MotorLayer();
        MotorLayer motorB = new MotorLayer();
        ObsHasher hasher = new ObsHasher();
        long[] tickCount = {0};
        java.util.Random inputs = new java.util.Random(42);

        EnvModServerEntrypoint.LOGGER.info("[EnvMod] duel start: maxTicks={} snapshot={} blocks",
            maxTicks, snapshot.size());

        TickGate.setPerTickTask(() -> {
            // scripted approach + aim inputs (Agent behavior is M2 policy; M1 uses scripted baseline)
            double dyA = (inputs.nextDouble() - 0.5) * 6.0;
            double dpA = (inputs.nextDouble() - 0.5) * 3.0;
            double dyB = (inputs.nextDouble() - 0.5) * 6.0;
            double dpB = (inputs.nextDouble() - 0.5) * 3.0;
            motorA.applyMouse(a.player(), dyA, dpA);
            motorB.applyMouse(b.player(), dyB, dpB);

            // aim + walk toward each other
            faceTowards(a.player(), b.player());
            faceTowards(b.player(), a.player());
            a.input(0.0f, 1.0f, false, false);
            b.input(0.0f, 1.0f, false, false);

            // attack if within reach and cooldown ready
            double distSq = a.player().getPos().squaredDistanceTo(b.player().getPos());
            if (distSq < 9.0 && motorA.canClick(tickCount[0]) && tickCount[0] % 16 == 0) {
                a.attack(b.player(), false);
                motorA.onClick(tickCount[0]);
            }
            if (distSq < 9.0 && motorB.canClick(tickCount[0]) && tickCount[0] % 16 == 1) {
                b.attack(a.player(), false);
                motorB.onClick(tickCount[0]);
            }

            // capture replay + hash
            replay.capture(tickCount[0], env.players(),
                new String[]{"fwd:" + (tickCount[0] % 16 == 0), "fwd:" + (tickCount[0] % 16 == 1)});
            hasher.onNextTick(world);

            tickCount[0]++;
            if (tickCount[0] % 200 == 0) {
                EnvModServerEntrypoint.LOGGER.info("[EnvMod] duel t={} A hp={} B hp={} dist={}",
                    tickCount[0],
                    String.format(java.util.Locale.ROOT, "%.1f", a.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", b.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.2f", Math.sqrt(distSq)));
            }

            // episode end: maxTicks reached or a player dies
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

    /** Yaw to look at the target entity from the current position. */
    private static void faceTowards(PlayerEntity self, PlayerEntity target) {
        Vec3d diff = target.getEyePos().subtract(self.getEyePos());
        float yaw = (float) Math.toDegrees(Math.atan2(-diff.x, diff.z));
        float pitch = (float) Math.toDegrees(-Math.atan2(diff.y, Math.sqrt(diff.x * diff.x + diff.z * diff.z)));
        self.setYaw(yaw);
        self.setPitch(Math.max(-90.0f, Math.min(90.0f, pitch)));
    }
}
