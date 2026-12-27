package dev.mcrl.envmod.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.player.VirtualPlayer;
import net.minecraft.item.ItemStack;
import net.minecraft.item.Items;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.math.BlockPos;

/**
 * M0 spike command: {@code /envmod demo [ticks]} spawns two virtual players and
 * has them fight via vanilla input packets only (move + attack). The damage,
 * cooldowns, knockback and criticals come from vanilla 1.21.1 combat code.
 */
public final class EnvModCommands {

    private EnvModCommands() {
    }

    public static void register(CommandDispatcher<ServerCommandSource> dispatcher) {
        dispatcher.register(CommandManager.literal("envmod")
            .requires(source -> source.hasPermissionLevel(2))
            .then(CommandManager.literal("demo")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(1, 24000))
                    .executes(context -> runDemo(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks")))))
            .then(CommandManager.literal("benchmark")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(1, 200000))
                    .executes(context -> runBenchmark(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks")))))
            .then(CommandManager.literal("determinism")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(100, 100000))
                    .executes(context -> {
                        dev.mcrl.envmod.env.DeterminismRun.start(
                            context.getSource(),
                            IntegerArgumentType.getInteger(context, "ticks"));
                        return 1;
                    }))));
    }

    private static int runBenchmark(ServerCommandSource source, int ticks) {
        long start = System.nanoTime();
        dev.mcrl.envmod.tick.TickGate.startBenchmark(ticks, () -> {
            double realSeconds = (System.nanoTime() - start) / 1_000_000_000.0;
            double virtualTps = ticks / realSeconds;
            String verdict = virtualTps > 120.0 ? "PASS(>120 TPS)" : "FAIL(<=120 TPS)";
            EnvModServerEntrypoint.LOGGER.info(
                "[EnvMod] benchmark: {} virtual ticks in {} real seconds -> {} virtual TPS | target>120: {}",
                ticks, String.format(java.util.Locale.ROOT, "%.3f", realSeconds),
                String.format(java.util.Locale.ROOT, "%.1f", virtualTps), verdict);
        });
        return 1;
    }

    private static int runDemo(ServerCommandSource source, int ticks) {
        ServerWorld world = source.getServer().getOverworld();
        if (world == null) {
            source.sendError(Text.literal("overworld missing"));
            return 0;
        }
        VirtualPlayer a = VirtualPlayer.create(source.getServer(), world, "EnvA");
        VirtualPlayer b = VirtualPlayer.create(source.getServer(), world, "EnvB");
        dev.mcrl.envmod.kit.SwordKit.equip(a.player());
        dev.mcrl.envmod.kit.SwordKit.equip(b.player());
        // face each other from diagonal spawn points, 2 blocks apart (sword reach)
        a.player().refreshPositionAndAngles(0.5, 4.0, 2.5, -90.0f, 0.0f);
        b.player().refreshPositionAndAngles(2.5, 4.0, 2.5, 90.0f, 0.0f);
        // onPlayerConnect queued a teleport to the world spawn; re-issue + clear so
        // movement input is not ignored while waiting for a teleport ACK.
        a.handler().requestTeleport(0.5, 4.0, 2.5, -90.0f, 0.0f);
        b.handler().requestTeleport(2.5, 4.0, 2.5, 90.0f, 0.0f);
        a.handler().syncWithPlayerPosition();
        b.handler().syncWithPlayerPosition();
        // Vanilla join protection lasts 60 ticks and only decays in the player tick;
        // the env treats virtual players as already-settled, so clear it. Combat itself
        // stays 100% vanilla (damage/knockback/cooldown all come from PlayerEntity.attack).
        a.player().joinInvulnerabilityTicks = 0;
        b.player().joinInvulnerabilityTicks = 0;
        // Vanilla seeds each entity's physics RNG from wall-clock nanotime, which breaks
        // same-seed determinism. Virtual players get fixed seeds instead — env setup,
        // not a combat change (all combat resolution stays vanilla).
        a.player().random = net.minecraft.util.math.random.Random.create(0xA11CE);
        b.player().random = net.minecraft.util.math.random.Random.create(0xB0B5E);

        EnvModServerEntrypoint.LOGGER.info("[EnvMod] demo start: {} virtual ticks, A={} B={}",
            ticks, a.player().getPos(), b.player().getPos());

        for (int i = 0; i < ticks; i++) {
            // simple approach inputs through the vanilla handler
            a.input(0.0f, 1.0f, false, false);
            b.input(0.0f, 1.0f, false, false);
            if (i == 10) {
                boolean reach = a.player().canInteractWithEntity(b.player(), 1.0);
                net.minecraft.entity.Entity resolved = world.getEntityById(b.player().getId());
                a.attack(b.player(), false);
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] probe attack: reach={} resolved={} B hp={} hurtTime={} invuln={}",
                    reach, resolved != null ? resolved.getName().getString() : "null",
                    b.player().getHealth(), b.player().hurtTime, b.player().isInvulnerable());
            }
            if (i % 40 == 0) {
                EnvModServerEntrypoint.LOGGER.info("[EnvMod] t={} A@{} hp={} cd={} | B@{} hp={}",
                    i, fmt(a.player().getBlockPos()), a.player().getHealth(),
                    String.format(java.util.Locale.ROOT, "%.2f", a.player().getAttackCooldownProgress(0.0f)),
                    fmt(b.player().getBlockPos()), b.player().getHealth());
            }
        }
        source.sendMessage(Text.literal(String.format(
            java.util.Locale.ROOT, "[EnvMod] demo done: A hp=%.1f, B hp=%.1f",
            a.player().getHealth(), b.player().getHealth())));
        return 1;
    }

    private static String fmt(BlockPos pos) {
        return pos.getX() + "," + pos.getY() + "," + pos.getZ();
    }
}
