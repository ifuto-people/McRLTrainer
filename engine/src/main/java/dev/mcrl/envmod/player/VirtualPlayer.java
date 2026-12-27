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
    private double lastX;
    private double lastY;
    private double lastZ;
    private boolean posed;
    private int forwardTicks;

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

    /** Vanilla movement input packet. On foot, Yarn 1.21.1 {@code updateInput} ignores the packet unless riding. */
    public void input(float sideways, float forward, boolean jumping, boolean sneaking) {
        this.connection.receive(new PlayerInputC2SPacket(sideways, forward, jumping, sneaking));
        this.player.sidewaysSpeed = sideways;
        this.player.forwardSpeed = forward;
        this.player.setJumping(jumping);
        this.player.setSneaking(sneaking);
    }

    /**
     * Spec §6.3: sprint turns on only after W has been held for 10 consecutive ticks.
     * Releasing W clears the counter, which is how a crit drops sprint without a sprint head.
     */
    public boolean noteForward(float forward) {
        if (forward > 0.0f) {
            this.forwardTicks++;
        } else {
            this.forwardTicks = 0;
        }
        return this.forwardTicks >= 10;
    }

    /**
     * Reports the pose the server just simulated, the same packet a client sends after moving.
     * Without it the connection treats the player as floating and never updates the last pose.
     *
     * <p>Vanilla updates a player's fall distance from the movement packet delta. The server has
     * already moved this virtual player, so that delta is ~0 and fallDistance stays 0. When the
     * packet did not account for the step, apply the same {@code handleFall} the client packet
     * would have applied.
     */
    public void commitPose() {
        double x = this.player.getX();
        double y = this.player.getY();
        double z = this.player.getZ();
        boolean onGround = this.player.isOnGround();
        float fallBefore = this.player.fallDistance;
        this.connection.receive(new PlayerMoveC2SPacket.Full(
            x, y, z, this.player.getYaw(), this.player.getPitch(), onGround));
        if (this.posed) {
            double dx = x - this.lastX;
            double dy = y - this.lastY;
            double dz = z - this.lastZ;
            boolean moved = Math.abs(dx) + Math.abs(dy) + Math.abs(dz) > 1.0e-4;
            boolean packetKeptFall = this.player.fallDistance != fallBefore
                || (onGround && fallBefore > 0.0f && this.player.fallDistance == 0.0f);
            if (moved && !packetKeptFall) {
                this.player.handleFall(dx, dy, dz, onGround);
            }
        }
        this.lastX = x;
        this.lastY = y;
        this.lastZ = z;
        this.posed = true;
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
