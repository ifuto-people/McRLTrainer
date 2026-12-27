package dev.mcrl.envmod.bootstrap;

import net.fabricmc.api.DedicatedServerModInitializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Fabric dedicated-server entrypoint. M0 scope: log boot, verify vanilla server
 * boots with the mod loaded. Platform/tick/env wiring lands with the lockstep spike.
 */
public final class EnvModServerEntrypoint implements DedicatedServerModInitializer {
    public static final String MOD_ID = "envmod";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    @Override
    public void onInitializeServer() {
        LOGGER.info("[EnvMod] boot: Minecraft 1.21.1, vanilla combat, local-only training env");
        java.nio.file.Path gameDir = net.fabricmc.loader.api.FabricLoader.getInstance().getGameDir();
        dev.mcrl.envmod.perf.HardwareProbe.probeAndRecord(gameDir);
    }
}
