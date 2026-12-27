package dev.mcrl.envmod.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;

/**
 * {@code /envmod imitate <ticks> [arenas]}: both sides run the Quantum sword teacher
 * and record the inputs the learner must copy. The teacher is not used at inference.
 */
public final class ImitateCommand {

    private ImitateCommand() {
    }

    public static void register(CommandDispatcher<ServerCommandSource> dispatcher) {
        dispatcher.register(CommandManager.literal("envmod")
            .requires(source -> source.hasPermissionLevel(2))
            .then(CommandManager.literal("imitate")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(20, 24000))
                    .executes(context -> AiDuelCommand.runImitate(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks"),
                        4))
                    .then(CommandManager.argument("arenas", IntegerArgumentType.integer(1, 8))
                        .executes(context -> AiDuelCommand.runImitate(
                            context.getSource(),
                            IntegerArgumentType.getInteger(context, "ticks"),
                            IntegerArgumentType.getInteger(context, "arenas"))))))
            .then(CommandManager.literal("dagger")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(20, 24000))
                    .executes(context -> AiDuelCommand.runDagger(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks"),
                        4))
                    .then(CommandManager.argument("arenas", IntegerArgumentType.integer(1, 8))
                        .executes(context -> AiDuelCommand.runDagger(
                            context.getSource(),
                            IntegerArgumentType.getInteger(context, "ticks"),
                            IntegerArgumentType.getInteger(context, "arenas")))))));
    }
}
