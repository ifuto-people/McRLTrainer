package dev.mcrl.envmod.mixin;

import com.mojang.brigadier.CommandDispatcher;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.command.AiDuelCommand;
import dev.mcrl.envmod.command.DuelCommands;
import dev.mcrl.envmod.command.EnvModCommands;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Registers EnvMod commands on the vanilla dispatcher without Fabric API.
 * CommandManager ctor (verified Yarn 1.21.1):
 * {@code CommandManager(RegistrationEnvironment, CommandRegistryAccess)}.
 */
@Mixin(CommandManager.class)
public abstract class CommandManagerMixin {
    @Shadow @Final private com.mojang.brigadier.CommandDispatcher<ServerCommandSource> dispatcher;

    @Inject(method = "<init>", at = @At("RETURN"))
    private void envmod$registerCommands(CommandManager.RegistrationEnvironment environment,
                                         net.minecraft.command.CommandRegistryAccess registryAccess,
                                         CallbackInfo ci) {
        EnvModServerEntrypoint.LOGGER.info("[EnvMod] registering commands into vanilla dispatcher");
        EnvModCommands.register(this.dispatcher);
        DuelCommands.register(this.dispatcher);
        AiDuelCommand.register(this.dispatcher);
        dev.mcrl.envmod.command.ImitateCommand.register(this.dispatcher);
    }
}
