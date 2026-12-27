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
 * All-On sword decisions ported from Quantum MASTER: crit, p-crit, s-crit, strafe,
 * S-tap, and jump reset. Recorded outputs stay ordinary policy actions.
 * A crit releases W for that tick so sprint drops; the action space has no sprint head.
 * Inference never calls this class.
 */
public final class QuantumSwordTeacher {

    private static final double YAW_LIMIT = 30.0;
    private static final double PITCH_LIMIT = 17.5;
    private static final double REACH = 3.0;

    private int hitcd;
    private int strafecd;
    private boolean strafeLeft;
    private int adTapTicks;
    private int adTapWait;
    private boolean adTapLeft;

    public OnnxPolicy.PolicyOutput act(ServerPlayerEntity self, ServerPlayerEntity target) {
        if (this.hitcd > 0) {
            this.hitcd--;
        }
        if (this.strafecd > 0) {
            this.strafecd--;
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
        boolean pcrit = target.hurtTime > 0;
        boolean falling = !self.isOnGround() && self.fallDistance > 0.0f && self.getVelocity().y <= -0.08;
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
        boolean ready = this.hitcd <= 0 && charged && onTarget;

        boolean jump = self.isOnGround() && (blockedAhead(self) || self.hurtTime > 0
            || (this.hitcd <= 9 && distance <= 3.5 && !pcrit));
        boolean critClick = ready && falling;
        boolean comboClick = ready && !falling && !pcrit && (self.isOnGround() || self.getVelocity().y > -0.08);
        boolean click = critClick || comboClick;
        if (click) {
            this.hitcd = 11;
        }

        int moveX = 0;
        int moveZ = 1;
        if (this.adTapWait > 0) {
            this.adTapWait--;
        }
        // AD tap is a short left-right wobble. Labels stay ordinary A/D actions for the policy.
        if (distance <= 3.8 && this.adTapTicks <= 0 && this.adTapWait <= 0
            && self.getRandom().nextFloat() < 0.10f) {
            this.adTapTicks = 8;
            this.adTapLeft = self.getRandom().nextBoolean();
        }
        if (this.adTapTicks > 0) {
            moveX = this.adTapLeft ? 1 : 2;
            this.adTapTicks--;
            if ((this.adTapTicks & 1) == 0) {
                this.adTapLeft = !this.adTapLeft;
            }
            if (this.adTapTicks == 0) {
                this.adTapWait = 18 + self.getRandom().nextInt(16);
            }
        } else if (self.isOnGround() && distance <= 3.8) {
            if (this.strafecd <= 0) {
                this.strafeLeft = self.getRandom().nextBoolean();
                this.strafecd = 5;
            }
            moveX = this.strafeLeft ? 1 : 2;
        }
        // S-tap / S-crit: step back while the swing recovers, including the falling crit window.
        if (this.hitcd >= 7 || (falling && this.hitcd > 0)) {
            moveZ = 2;
        } else if (critClick && self.isSprinting()) {
            // Drop sprint with a legal W release so the crit is not replaced by sprint-knockback.
            moveZ = 0;
        }

        int[] actions = new int[11];
        actions[0] = moveX;
        actions[1] = moveZ;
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
