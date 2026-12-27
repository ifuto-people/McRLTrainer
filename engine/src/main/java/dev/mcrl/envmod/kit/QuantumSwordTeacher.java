package dev.mcrl.envmod.kit;

import dev.mcrl.envmod.env.CrosshairPick;
import dev.mcrl.envmod.infer.OnnxPolicy;
import net.minecraft.entity.Entity;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.World;

/**
 * Sword decisions ported from Quantum's PvP Practice sword preset.
 * The teacher aims and times hits. Recorded outputs are ordinary policy actions:
 * categorical indices, and mouse deltas already divided by the 30° / 17.5° motor limits.
 * Inference never calls this class.
 */
public final class QuantumSwordTeacher {

    private static final double YAW_LIMIT = 30.0;
    private static final double PITCH_LIMIT = 17.5;
    private static final double REACH = 3.0;

    private int hitcd;

    public OnnxPolicy.PolicyOutput act(ServerPlayerEntity self, ServerPlayerEntity target) {
        if (this.hitcd > 0) {
            this.hitcd--;
        }

        Vec3d eye = self.getEyePos();
        Vec3d aim = target.getEyePos().add(0.0, -0.2, 0.0);
        double dx = aim.x - eye.x;
        double dy = aim.y - eye.y;
        double dz = aim.z - eye.z;
        double horiz = Math.sqrt(dx * dx + dz * dz);
        float wantYaw = (float) (MathHelper.atan2(-dx, dz) * (180.0 / Math.PI));
        float wantPitch = (float) (-(MathHelper.atan2(dy, horiz) * (180.0 / Math.PI)));
        double yawErr = MathHelper.wrapDegrees(wantYaw - self.getYaw());
        double pitchErr = wantPitch - self.getPitch();
        double appliedYaw = clamp(yawErr, YAW_LIMIT);
        double appliedPitch = clamp(pitchErr, PITCH_LIMIT);
        double dyaw = appliedYaw / YAW_LIMIT;
        double dpitch = appliedPitch / PITCH_LIMIT;

        double distance = self.getEyePos().distanceTo(target.getBoundingBox().getCenter());
        boolean forward = true;
        boolean jump = self.isOnGround() && (blockedAhead(self) || (this.hitcd <= 9 && distance <= 3.5));

        boolean fallingCrit = !self.isOnGround() && self.getVelocity().y <= -0.3;
        boolean charged = self.getAttackCooldownProgress(0.0f) >= 0.9f;
        float savedYaw = self.getYaw();
        float savedPitch = self.getPitch();
        float savedHead = self.getHeadYaw();
        self.setYaw(savedYaw + (float) appliedYaw);
        self.setPitch(MathHelper.clamp(savedPitch + (float) appliedPitch, -90.0f, 90.0f));
        self.setHeadYaw(self.getYaw());
        Entity crosshair = CrosshairPick.targetedEntity(self);
        self.setYaw(savedYaw);
        self.setPitch(savedPitch);
        self.setHeadYaw(savedHead);
        boolean onTarget = crosshair == target && distance <= REACH + 0.2;
        boolean click = this.hitcd <= 0 && charged && onTarget && (fallingCrit || self.isOnGround() || self.getVelocity().y > -0.08);
        if (click) {
            this.hitcd = fallingCrit ? 11 : 11;
        }

        int[] actions = new int[11];
        actions[0] = 0;
        actions[1] = forward ? 1 : 0;
        actions[2] = jump ? 1 : 0;
        actions[3] = click ? 1 : 0;
        return new OnnxPolicy.PolicyOutput(actions, dyaw, dpitch, 0.0f, new float[128]);
    }

    private static boolean blockedAhead(ServerPlayerEntity self) {
        Vec3d look = self.getRotationVector(0.0f, self.getYaw());
        World world = self.getWorld();
        BlockPos front = BlockPos.ofFloored(self.getX() + look.x, self.getY(), self.getZ() + look.z);
        return !world.getBlockState(front).getCollisionShape(world, front).isEmpty()
            && world.getBlockState(front.up()).getCollisionShape(world, front.up()).isEmpty();
    }

    private static double clamp(double value, double limit) {
        return Math.max(-limit, Math.min(limit, value));
    }
}
