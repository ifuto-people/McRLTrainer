package dev.mcrl.envmod.mixin;

import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;

import java.util.function.BooleanSupplier;

/**
 * M0 spike: tick boundary hook. Observes vanilla {@code MinecraftServer#tick(BooleanSupplier)}
 * (descriptor verified via Yarn 1.21.1 javap). The lockstep gate will park/resume here in M1.
 */
@Mixin(MinecraftServer.class)
public abstract class MinecraftServerTickMixin {
    private static long envmod$lastLoggedTick;
    private static long envmod$tickCount;

    @Inject(method = "tick", at = @At("TAIL"))
    private void envmod$afterTick(BooleanSupplier shouldKeepTicking, CallbackInfo ci) {
        envmod$tickCount++;
        MinecraftServer server = (MinecraftServer) (Object) this;
        if (envmod$tickCount - envmod$lastLoggedTick >= 600L) {
            envmod$lastLoggedTick = envmod$tickCount;
            EnvModServerEntrypoint.LOGGER.info("[EnvMod] tick boundary observation: server ticks={}, tps-ish ok, players={}",
                envmod$tickCount, server.getPlayerManager().getCurrentPlayerCount());
        }
    }
}
