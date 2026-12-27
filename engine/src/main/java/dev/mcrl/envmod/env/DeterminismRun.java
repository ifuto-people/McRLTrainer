package dev.mcrl.envmod.env;

import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.player.VirtualPlayer;
import dev.mcrl.envmod.tick.TickGate;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.world.ServerWorld;

/**
 * Determinism test (M0 AC-7): two virtual players run a fixed scripted input
 * sequence (no combat) while a rolling world hash is sampled every 100 ticks.
 * Run twice with the same world seed; the hash sequences must be identical.
 */
public final class DeterminismRun {

    private DeterminismRun() {
    }

    public static void start(ServerCommandSource source, int ticks) {
        ServerWorld world = source.getServer().getOverworld();
        if (world == null) {
            source.sendError(net.minecraft.text.Text.literal("overworld missing"));
            return;
        }
        VirtualPlayer a = VirtualPlayer.create(source.getServer(), world, "DetA");
        VirtualPlayer b = VirtualPlayer.create(source.getServer(), world, "DetB");
        a.handler().requestTeleport(0.5, 4.0, 2.5, 0.0f, 0.0f);
        b.handler().requestTeleport(6.5, 4.0, 2.5, 180.0f, 0.0f);
        a.handler().syncWithPlayerPosition();
        b.handler().syncWithPlayerPosition();
        a.player().joinInvulnerabilityTicks = 0;
        b.player().joinInvulnerabilityTicks = 0;
        a.player().random = net.minecraft.util.math.random.Random.create(0xA11CE);
        b.player().random = net.minecraft.util.math.random.Random.create(0xB0B5E);

        ObsHasher hasher = new ObsHasher();
        long[] tickCount = {0};
        long seed = 12345L; // scripted deterministic inputs
        java.util.Random random = new java.util.Random(seed);

        TickGate.setPerTickTask(() -> {
            // scripted inputs: fixed random walk pattern from seed 12345
            float aForward = random.nextFloat() - 0.5f;
            float bForward = random.nextFloat() - 0.5f;
            a.input(0.0f, aForward, false, false);
            b.input(0.0f, bForward, false, false);
            hasher.onNextTick(world);
            tickCount[0]++;
            if (tickCount[0] % 100 == 0) {
                EnvModServerEntrypoint.LOGGER.info("[EnvMod][determinism] tick={} hash={}",
                    tickCount[0], hasher.hexNow());
            }
            if (tickCount[0] >= ticks) {
                EnvModServerEntrypoint.LOGGER.info("[EnvMod][determinism] final tick={} hash={}",
                    tickCount[0], hasher.hexNow());
                TickGate.setPerTickTask(null);
                TickGate.setUnthrottled(false);
            }
        });
        TickGate.setUnthrottled(true);
        EnvModServerEntrypoint.LOGGER.info("[EnvMod][determinism] run started: {} ticks, world seed from level", ticks);
    }
}
