package dev.mcrl.envmod.mixin;

import dev.mcrl.envmod.tick.TickGate;
import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.function.BooleanSupplier;

/**
 * Tick boundary injection (verified Yarn 1.21.1):
 * - after {@code MinecraftServer#tick(BooleanSupplier)}: benchmark tick counting
 * - {@code waitForTasks} is the loop's sleep point; skipping it while unthrottled
 *   makes virtual ticks run back-to-back (the EnvMod tick gate, /tick independent).
 */
@Mixin(MinecraftServer.class)
public abstract class MinecraftServerTickGateMixin {

    @Inject(method = "tick(Ljava/util/function/BooleanSupplier;)V", at = @At("TAIL"))
    private void envmod$afterTick(BooleanSupplier shouldKeepTicking, CallbackInfo ci) {
        TickGate.onTick();
    }

    /**
     * The vanilla 50 ms pacing lives in {@code runTasksTillTickEnd} (spin-park until the
     * next tick budget). While the gate is unthrottled we skip it so virtual ticks run
     * back-to-back — this is the EnvMod tick gate, independent of {@code /tick}.
     */
    @Inject(method = "runTasksTillTickEnd", at = @At("HEAD"), cancellable = true)
    private void envmod$skipPacingDuringBenchmark(CallbackInfo ci) {
        if (TickGate.unthrottled()) {
            // Drain ready tasks, then skip only the 50 ms wait.
            MinecraftServer server = (MinecraftServer) (Object) this;
            while (server.runTask()) {
            }
            ci.cancel();
        }
    }
}
