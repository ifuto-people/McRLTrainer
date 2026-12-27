package dev.mcrl.envmod.mixin;

import net.minecraft.server.network.ServerPlayNetworkHandler;
import net.minecraft.server.network.ServerPlayerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * A real client reports its position every tick, and the server rewinds its own
 * simulation back to the last reported pose. Virtual players have no client, so
 * that rewind froze them in place and cancelled knockback.
 */
@Mixin(ServerPlayNetworkHandler.class)
public abstract class VirtualPlayerMovementMixin {

    @Shadow
    public ServerPlayerEntity player;

    @Redirect(
        method = "tick",
        at = @At(
            value = "INVOKE",
            target = "Lnet/minecraft/server/network/ServerPlayerEntity;updatePositionAndAngles(DDDFF)V"
        )
    )
    private void envmod$keepSimulatedPose(ServerPlayerEntity self, double x, double y, double z, float yaw, float pitch) {
        String name = self.getName().getString();
        if (name.startsWith("AgentAI") || name.startsWith("Opponent") || name.startsWith("HumanBot")) {
            return;
        }
        self.updatePositionAndAngles(x, y, z, yaw, pitch);
    }
}
