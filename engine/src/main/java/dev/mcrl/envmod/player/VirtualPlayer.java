package dev.mcrl.envmod.player;

import com.mojang.authlib.GameProfile;
import java.util.UUID;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ConnectedClientData;
import net.minecraft.server.network.ServerPlayNetworkHandler;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.network.packet.c2s.common.SyncedClientOptions;
import net.minecraft.network.packet.c2s.play.HandSwingC2SPacket;
import net.minecraft.network.packet.c2s.play.PlayerInputC2SPacket;
import net.minecraft.network.packet.c2s.play.PlayerInteractEntityC2SPacket;
import net.minecraft.network.packet.c2s.play.PlayerMoveC2SPacket;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.Hand;

/**
 * A real vanilla {@link ServerPlayerEntity} driven by packets through the normal
 * {@link ServerPlayNetworkHandler} path. No combat shortcuts: attacks go out as
 * {@link PlayerInteractEntityC2SPacket#attack}, movement as {@link PlayerInputC2SPacket}.
 */
public final class VirtualPlayer {
    private final ServerPlayerEntity player;
    private final ServerPlayNetworkHandler handler;
    private final NullConnection connection;

    private VirtualPlayer(ServerPlayerEntity player, ServerPlayNetworkHandler handler, NullConnection connection) {
        this.player = player;
        this.handler = handler;
        this.connection = connection;
    }

    public ServerPlayNetworkHandler handler() {
        return this.handler;
    }

    /** Creates and joins the player through the vanilla {@code onPlayerConnect} path. */
    public static VirtualPlayer create(MinecraftServer server, ServerWorld world, String name) {
        GameProfile profile = new GameProfile(UUID.nameUUIDFromBytes(name.getBytes(java.nio.charset.StandardCharsets.UTF_8)), name);
        NullConnection connection = new NullConnection();
        ServerPlayerEntity player = new ServerPlayerEntity(server, world, profile, SyncedClientOptions.createDefault());
        ServerPlayNetworkHandler handler = new ServerPlayNetworkHandler(server, connection, player, ConnectedClientData.createDefault(profile, false));
        connection.setListener(handler);
        server.getPlayerManager().onPlayerConnect(connection, player, ConnectedClientData.createDefault(profile, false));
        // Manual connections are not accepted by the listening socket, so the server never ticks them unless listed here.
        server.getNetworkIo().getConnections().add(connection);
        return new VirtualPlayer(player, handler, connection);
    }

    public ServerPlayerEntity player() {
        return this.player;
    }

    /** Vanilla movement input packet. */
    public void input(float sideways, float forward, boolean jumping, boolean sneaking) {
        this.connection.receive(new PlayerInputC2SPacket(sideways, forward, jumping, sneaking));
    }

    /**
     * Reports the pose the server just simulated, the same packet a client sends after moving.
     * Without it the connection treats the player as floating and never updates the last pose.
     */
    public void commitPose() {
        this.connection.receive(new PlayerMoveC2SPacket.Full(
            this.player.getX(), this.player.getY(), this.player.getZ(),
            this.player.getYaw(), this.player.getPitch(), this.player.isOnGround()));
    }

    /** Vanilla attack packet through the interact-entity handler. */
    public void attack(net.minecraft.entity.Entity target, boolean sneaking) {
        this.connection.receive(PlayerInteractEntityC2SPacket.attack(target, sneaking));
    }

    /** Vanilla left-click swing. Misses still swing; they do not invent a target. */
    public void swing() {
        this.connection.receive(new HandSwingC2SPacket(Hand.MAIN_HAND));
    }
}
