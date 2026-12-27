package dev.mcrl.envmod.tick;

import net.fabricmc.api.ModInitializer;

/**
 * Lockstep tick gate (M0 spike).
 *
 * Unthrottled mode: while active, the tick loop's task wait is skipped so virtual
 * ticks run back-to-back — used by the 1200-tick benchmark to measure achievable
 * virtual TPS. Park/resume for lockstep env.step() lands in M1 on the same gate.
 */
public final class TickGate {
    private static volatile boolean unthrottled;
    private static volatile boolean closeWhenCounted;
    private static long startNanos;
    private static long targetTicks;
    private static long countedTicks;
    private static Runnable onDone;
    private static Runnable perTickTask;

    private TickGate() {
    }

    public static boolean unthrottled() {
        return unthrottled;
    }

    public static void setUnthrottled(boolean value) {
        unthrottled = value;
        if (value) {
            closeWhenCounted = false;
        }
    }

    public static void setPerTickTask(Runnable task) {
        perTickTask = task;
    }

    /** Starts an unthrottled benchmark window; {@code onDone} runs on the server thread at the end. */
    public static void startBenchmark(long ticks, Runnable onDone) {
        targetTicks = ticks;
        countedTicks = 0;
        startNanos = System.nanoTime();
        TickGate.onDone = onDone;
        closeWhenCounted = true;
        unthrottled = true;
        dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint.LOGGER.info(
            "[EnvMod] benchmark window opened: target={} ticks (unthrottled)", ticks);
    }

    /** Called from the tick-boundary mixin on the server thread. */
    public static void onTick() {
        Runnable task = perTickTask;
        if (task != null) {
            task.run();
        }
        if (!unthrottled || !closeWhenCounted) {
            return;
        }
        countedTicks++;
        if (countedTicks % 400 == 0) {
            dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint.LOGGER.info(
                "[EnvMod] benchmark progress {}/{}", countedTicks, targetTicks);
        }
        if (countedTicks >= targetTicks) {
            unthrottled = false;
            closeWhenCounted = false;
            long elapsedNanos = System.nanoTime() - startNanos;
            double seconds = elapsedNanos / 1_000_000_000.0;
            double tps = countedTicks / seconds;
            Runnable done = TickGate.onDone;
            TickGate.onDone = null;
            if (done != null) {
                done.run();
            }
        }
    }

    public static long countedTicks() {
        return countedTicks;
    }

    @SuppressWarnings("unused")
    private static ModInitializer unused() {
        return null;
    }
}
