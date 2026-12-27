package dev.mcrl.envmod.env;

import net.minecraft.entity.LivingEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.math.BlockPos;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;

/**
 * Determinism probe: folds world state into a rolling hash each tick.
 * Same seed + same inputs must produce the same hash sequence (M0 AC-7).
 * Includes entity positions/health/yaw + tick counter; deliberately excludes
 * non-deterministic noise (random particle state, time of day only via world time).
 */
public final class ObsHasher {

    private final MessageDigest digest;
    private long tick;

    public ObsHasher() {
        try {
            this.digest = MessageDigest.getInstance("SHA-256");
        } catch (Exception error) {
            throw new IllegalStateException(error);
        }
    }

    /** Folds one virtual tick of world state into the rolling hash. */
    public void onNextTick(ServerWorld world) {
        this.tick++;
        foldLong(this.tick); // relative tick — absolute world time includes pre-run idle jitter
        foldInt(world.getPlayers().size());
        for (var player : world.getPlayers()) {
            foldString(player.getGameProfile().getName());
            foldDouble(player.getX());
            foldDouble(player.getY());
            foldDouble(player.getZ());
            foldFloat(player.getYaw());
            foldFloat(player.getPitch());
            foldFloat(player.getHealth());
            foldInt(player.getInventory().selectedSlot);
        }
        world.iterateEntities().forEach(entity -> {
            if (entity instanceof LivingEntity living) {
                foldString(entity.getType().toString());
                foldDouble(entity.getX());
                foldDouble(entity.getY());
                foldDouble(entity.getZ());
                foldFloat(living.getHealth());
            }
        });
        foldInt(world.getBottomY());
        foldInt(world.getTopY());
    }

    public String hexNow() {
        byte[] hash = this.digest.digest();
        StringBuilder hex = new StringBuilder(hash.length * 2);
        for (byte b : hash) {
            hex.append(String.format("%02x", b));
        }
        return hex.substring(0, 16);
    }

    private void foldLong(long value) {
        this.digest.update((byte) (value & 0xFF));
        this.digest.update((byte) ((value >> 8) & 0xFF));
        this.digest.update((byte) ((value >> 16) & 0xFF));
        this.digest.update((byte) ((value >> 24) & 0xFF));
        this.digest.update((byte) ((value >> 32) & 0xFF));
        this.digest.update((byte) ((value >> 40) & 0xFF));
        this.digest.update((byte) ((value >> 48) & 0xFF));
        this.digest.update((byte) ((value >> 56) & 0xFF));
    }

    private void foldInt(int value) {
        foldLong(value);
    }

    private void foldFloat(float value) {
        foldLong(Float.floatToIntBits(value));
    }

    private void foldDouble(double value) {
        foldLong(Double.doubleToLongBits(value));
    }

    private void foldString(String value) {
        this.digest.update(value.getBytes(StandardCharsets.UTF_8));
        this.digest.update((byte) 0);
    }
}
