package dev.mcrl.envmod.human;

import net.minecraft.server.network.ServerPlayerEntity;

/**
 * Motor Layer (spec §6.3): converts policy actions into vanilla input packets with
 * human-constrained timing. M1 implements the core constraints; the full distribution
 * suite (reaction delay lognormal, saccade model) is exercised by MotorDistributionTest.
 *
 * <p>Vanilla input path: the Motor Layer only produces input values that the caller
 * sends as {@code PlayerInputC2SPacket} / {@code PlayerInteractEntityC2SPacket} —
 * never direct damage calls.
 */
public final class MotorLayer {

    private final Config config;
    private long lastClickTick = -100;

    public record Config(
        double yawMaxDegPerTick,    // 600°/s ÷ 20 ticks = 30°/tick
        double pitchMaxDegPerTick,  // 350°/s ÷ 20 ticks = 17.5°/tick
        int clickIntervalMinTicks,  // 3
        double cpsMax               // 12
    ) {
        public static Config defaults() {
            return new Config(30.0, 17.5, 3, 12.0);
        }
    }

    public MotorLayer(Config config) {
        this.config = config;
    }

    public MotorLayer() {
        this(Config.defaults());
    }

    /**
     * Applies mouse rotation server-side (broadcast via entity tracker to viewers),
     * clamped to human angular velocity limits.
     */
    public void applyMouse(ServerPlayerEntity player, double deltaYaw, double deltaPitch) {
        double dy = clamp(deltaYaw, this.config.yawMaxDegPerTick());
        double dp = clamp(deltaPitch, this.config.pitchMaxDegPerTick());
        float yaw = clampYaw(player.getYaw() + (float) dy);
        float pitch = clampPitch(player.getPitch() + (float) dp);
        player.setYaw(yaw);
        player.setPitch(pitch);
        // Crosshair raycasts use LivingEntity.getYaw(1.0F), which returns headYaw.
        player.setHeadYaw(yaw);
        player.prevHeadYaw = yaw;
        player.setBodyYaw(yaw);
    }

    /** Click pacing: 3-tick minimum interval, CPS cap. */
    public boolean canClick(long tick) {
        return tick - this.lastClickTick >= this.config.clickIntervalMinTicks();
    }

    public void onClick(long tick) {
        this.lastClickTick = tick;
    }

    /** Converts an action into vanilla movement input values for PlayerInputC2SPacket. */
    public InputValues toInput(Action action) {
        float forward = action.moveZ() > 0 ? 1.0f : action.moveZ() < 0 ? -1.0f : 0.0f;
        float sideways = action.moveX() > 0 ? 1.0f : action.moveX() < 0 ? -1.0f : 0.0f;
        return new InputValues(sideways, forward, action.jump(), false);
    }

    public record InputValues(float sideways, float forward, boolean jump, boolean sneaking) {
    }

    public record Action(
        int moveX,      // -1 A, 0 none, +1 D
        int moveZ,      // -1 S, 0 none, +1 W
        boolean jump,
        boolean lmb,
        boolean rmb,
        int hotbarSlot, // -1 no change
        double deltaYaw,
        double deltaPitch
    ) {
        public static Action idle() {
            return new Action(0, 0, false, false, false, -1, 0, 0);
        }
    }

    private static double clamp(double value, double max) {
        return Math.max(-max, Math.min(max, value));
    }

    private static float clampPitch(float pitch) {
        return Math.max(-90.0f, Math.min(90.0f, pitch));
    }

    private static float clampYaw(float yaw) {
        float wrapped = yaw % 360.0f;
        if (wrapped >= 180.0f) {
            wrapped -= 360.0f;
        }
        if (wrapped < -180.0f) {
            wrapped += 360.0f;
        }
        return wrapped;
    }
}
