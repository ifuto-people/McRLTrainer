package dev.mcrl.envmod.mixin;

import java.util.Set;
import net.minecraft.network.packet.c2s.play.TeleportConfirmC2SPacket;
import net.minecraft.network.packet.s2c.play.PositionFlag;
import net.minecraft.server.network.ServerPlayNetworkHandler;
import net.minecraft.server.network.ServerPlayerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Vanilla waits up to 20 ticks for TeleportConfirm. Virtual players have no client,
 * so an unconfirmed teleport snaps them back and freezes movement until then.
 */
@Mixin(ServerPlayNetworkHandler.class)
public abstract class VirtualPlayerTeleportMixin {

    @Shadow
    public ServerPlayerEntity player;

    @Shadow
    private int requestedTeleportId;

    @Inject(
        method = "requestTeleport(DDDFFLjava/util/Set;)V",
        at = @At("RETURN")
    )
    private void envmod$confirmVirtualTeleport(
        double x,
        double y,
        double z,
        float yaw,
        float pitch,
        Set<PositionFlag> flags,
        CallbackInfo ci
    ) {
        String name = this.player.getName().getString();
        if (!name.startsWith("AgentAI") && !name.startsWith("Opponent") && !name.startsWith("HumanBot")) {
            return;
        }
        ((ServerPlayNetworkHandler) (Object) this).onTeleportConfirm(
            new TeleportConfirmC2SPacket(this.requestedTeleportId));
    }
}
