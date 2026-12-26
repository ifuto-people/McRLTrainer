package dev.mcrl.envmod.player;

import io.netty.channel.embedded.EmbeddedChannel;
import net.minecraft.network.ClientConnection;
import net.minecraft.network.NetworkSide;
import net.minecraft.network.PacketCallbacks;
import net.minecraft.network.listener.PacketListener;
import net.minecraft.network.packet.Packet;

/**
 * Socketless connection for virtual players. Outbound packets (to the "client") are
 * dropped; the server-side input path is exercised by calling the vanilla
 * {@code ServerPlayNetworkHandler#onPlayerXxx} methods (exactly what the vanilla
 * network pipeline invokes after decoding an inbound packet).
 */
public final class NullConnection extends ClientConnection {
    private static final EmbeddedChannel FAKE_CHANNEL = new EmbeddedChannel();

    public NullConnection() {
        super(NetworkSide.SERVERBOUND);
        this.channel = FAKE_CHANNEL;
        this.address = new java.net.InetSocketAddress(java.net.InetAddress.getLoopbackAddress(), 0);
    }

    /** Vanilla outbound path: drop instead of writing to a socket. */
    @Override
    public void send(Packet<?> packet) {
        // intentional drop: no client is attached
    }

    @Override
    public void send(Packet<?> packet, PacketCallbacks callbacks) {
        // intentional drop
    }

    public void setListener(PacketListener listener) {
        this.packetListener = listener;
    }

    /** Mirrors vanilla handlePacket for anything not routed through typed calls. */
    @SuppressWarnings({"unchecked", "rawtypes"})
    public void receive(Packet packet) {
        PacketListener listener = this.getPacketListener();
        if (listener == null) {
            dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint.LOGGER.warn("[EnvMod] receive with no listener");
            return;
        }
        try {
            packet.apply(listener);
        } catch (Throwable error) {
            if ("OffThreadException".equals(error.getClass().getSimpleName())) {
                dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint.LOGGER.warn(
                    "[EnvMod] packet deferred by forceMainThread (OffThreadException)");
                return;
            }
            dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint.LOGGER.error("[EnvMod] packet apply failed", error);
        }
    }
}
