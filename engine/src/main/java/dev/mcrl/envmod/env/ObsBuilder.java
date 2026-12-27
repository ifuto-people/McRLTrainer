package dev.mcrl.envmod.env;

import net.minecraft.entity.LivingEntity;
import net.minecraft.entity.effect.StatusEffect;
import net.minecraft.entity.effect.StatusEffects;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.item.ItemStack;
import net.minecraft.registry.Registries;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Vec3d;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.world.RaycastContext;

/**
 * Builds the 450-float observation per spec §5. Feature offsets are the single source
 * of truth in {@link ObsLayout}; out-of-range writes throw at construction time.
 *
 * <p>Observation fairness (§0.2-5/6): the enemy block is zero-filled unless the enemy is
 * inside the FOV cone AND has line of sight. Enemy current HP is folded only when
 * {@code enemyHpDirect} is on (kit setting) and the enemy is visible.
 */
public final class ObsBuilder {

    private final float[] obs = new float[ObsLayout.SIZE];
    private final double fovHorizontalCos;
    private final double fovVerticalCos;

    public ObsBuilder(double fovHorizontalDeg, double fovVerticalDeg) {
        this.fovHorizontalCos = Math.cos(Math.toRadians(fovHorizontalDeg / 2.0));
        this.fovVerticalCos = Math.cos(Math.toRadians(fovVerticalDeg / 2.0));
    }

    public float[] obs() {
        return this.obs;
    }

    public void reset() {
        java.util.Arrays.fill(this.obs, 0.0f);
    }

    /** Fills the self block (offset 0, capacity 128). */
    public void buildSelf(PlayerEntity self) {
        Vec3d pos = self.getPos();
        set(ObsLayout.SELF_HP, (float) self.getHealth());
        set(ObsLayout.SELF_FOOD, self.getHungerManager().getFoodLevel());
        set(ObsLayout.SELF_X, (float) pos.x);
        set(ObsLayout.SELF_Y, (float) pos.y);
        set(ObsLayout.SELF_Z, (float) pos.z);
        set(ObsLayout.SELF_VX, (float) self.getVelocity().x);
        set(ObsLayout.SELF_VY, (float) self.getVelocity().y);
        set(ObsLayout.SELF_VZ, (float) self.getVelocity().z);
        double yawRad = Math.toRadians(self.getYaw());
        double pitchRad = Math.toRadians(self.getPitch());
        set(ObsLayout.SELF_YAW_SIN, (float) Math.sin(yawRad));
        set(ObsLayout.SELF_YAW_COS, (float) Math.cos(yawRad));
        set(ObsLayout.SELF_PITCH_SIN, (float) Math.sin(pitchRad));
        set(ObsLayout.SELF_PITCH_COS, (float) Math.cos(pitchRad));
        set(ObsLayout.SELF_ON_GROUND, self.isOnGround() ? 1.0f : 0.0f);
        set(ObsLayout.SELF_FALL_DISTANCE, self.fallDistance);
        set(ObsLayout.SELF_COOLDOWN, self.getAttackCooldownProgress(0.0f));
        set(ObsLayout.SELF_ARMOR, self.getArmor());
        set(ObsLayout.SELF_SELECTED_SLOT, self.getInventory().selectedSlot);
        set(ObsLayout.SELF_FIRE_TICKS, Math.min(self.getFireTicks(), 1000));
        // hotbar item class IDs (embedding side hashes the registry id; obs keeps raw id/1024)
        for (int slot = 0; slot < 9; slot++) {
            ItemStack stack = self.getInventory().getStack(slot);
            float id = stack.isEmpty() ? 0.0f
                : Registries.ITEM.getRawId(stack.getItem()) / 1024.0f;
            set(ObsLayout.SELF_HOTBAR_BASE + slot, id);
        }
    }

    /** Fills the enemy block (offset 128, capacity 64) with FOV/LOS gating. */
    public void buildEnemy(PlayerEntity self, LivingEntity enemy, boolean enemyHpDirect) {
        Vec3d eye = self.getEyePos();
        Vec3d targetCenter = enemy.getBoundingBox().getCenter();
        Vec3d toTarget = targetCenter.subtract(eye).normalize();

        if (!inFov(self, toTarget)) {
            writeEnemyMissing(self, enemy);
            return;
        }
        var hit = self.getWorld().raycast(new RaycastContext(
            eye, targetCenter,
            net.minecraft.world.RaycastContext.ShapeType.COLLIDER,
            net.minecraft.world.RaycastContext.FluidHandling.NONE,
            self));
        boolean los = hit.getType() == net.minecraft.util.hit.HitResult.Type.MISS
            || hit.getPos().distanceTo(targetCenter) < 1.0;
        if (!los) {
            writeEnemyMissing(self, enemy);
            return;
        }

        set(ObsLayout.ENEMY_VISIBLE, 1.0f);
        Vec3d pos = enemy.getPos();
        set(ObsLayout.ENEMY_DX, (float) (pos.x - self.getX()));
        set(ObsLayout.ENEMY_DY, (float) (pos.y - self.getY()));
        set(ObsLayout.ENEMY_DZ, (float) (pos.z - self.getZ()));
        set(ObsLayout.ENEMY_VX, (float) enemy.getVelocity().x);
        set(ObsLayout.ENEMY_VY, (float) enemy.getVelocity().y);
        set(ObsLayout.ENEMY_VZ, (float) enemy.getVelocity().z);
        set(ObsLayout.ENEMY_DISTANCE, (float) self.getEyePos().distanceTo(targetCenter));
        set(ObsLayout.ENEMY_ON_GROUND, enemy.isOnGround() ? 1.0f : 0.0f);
        set(ObsLayout.ENEMY_SPRINT, enemy.isSprinting() ? 1.0f : 0.0f);
        set(ObsLayout.ENEMY_HURT_TICKS, enemy.hurtTime);
        if (enemyHpDirect) {
            set(ObsLayout.ENEMY_HP_DIRECT, (float) enemy.getHealth());
        } else {
            set(ObsLayout.ENEMY_HP_DIRECT, 0.0f); // masked
        }
    }

    private boolean inFov(PlayerEntity self, Vec3d toTarget) {
        // horizontal: compare in XZ plane
        Vec3d look = self.getRotationVec(1.0f);
        double horizDot = toTarget.x * look.x + toTarget.z * look.z;
        double horizLen = Math.sqrt(toTarget.x * toTarget.x + toTarget.z * toTarget.z)
            * Math.sqrt(look.x * look.x + look.z * look.z);
        if (horizLen < 1.0E-6 || horizDot / horizLen < this.fovHorizontalCos) {
            return false;
        }
        // vertical: compare Y components
        double vertDot = toTarget.y * look.y;
        double vertLen = Math.abs(toTarget.y) * Math.abs(look.y);
        if (vertLen < 1.0E-6 || vertDot / vertLen < this.fovVerticalCos) {
            return false;
        }
        return true;
    }

    private void writeEnemyMissing(PlayerEntity self, LivingEntity enemy) {
        // spec §5.4: current state zero-filled, visible flag=0, last-seen relative pos + log1p(age)
        set(ObsLayout.ENEMY_VISIBLE, 0.0f);
        // last-seen: caller maintains; M1 keeps the last known offset fields as-is (decay in M2)
        set(ObsLayout.ENEMY_HP_DIRECT, 0.0f);
    }

    /** Fills the terrain block (offset 192, capacity 128) — self-centered only (§0.2-7). */
    public void buildTerrain(PlayerEntity self, ServerWorld world) {
        BlockPos center = self.getBlockPos();
        int i = 0;
        // 7x7 relative heights (y of highest non-air block, relative to self feet)
        for (int dz = -3; dz <= 3; dz++) {
            for (int dx = -3; dx <= 3; dx++) {
                int x = center.getX() + dx;
                int z = center.getZ() + dz;
                int surface = world.getTopY(net.minecraft.world.Heightmap.Type.MOTION_BLOCKING, x, z);
                set(ObsLayout.TERRAIN_HEIGHTS + i, surface - center.getY());
                i++;
            }
        }
        // 3x3x3 occupancy around feet
        i = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dz = -1; dz <= 1; dz++) {
                for (int dx = -1; dx <= 1; dx++) {
                    var state = world.getBlockState(center.add(dx, dy, dz));
                    set(ObsLayout.TERRAIN_OCCUPANCY + i, state.isAir() ? 0.0f : 1.0f);
                    i++;
                }
            }
        }
        // downward ray distance
        int down = 0;
        BlockPos cursor = center;
        while (down < 32 && world.getBlockState(cursor.down()).isAir()) {
            cursor = cursor.down();
            down++;
        }
        set(ObsLayout.TERRAIN_DOWN_RAY, down);
    }

    /** Fills the game block (offset 352, capacity 16). */
    public void buildGame(long elapsedTicks, long limitTicks, int arenaTypeId) {
        set(ObsLayout.GAME_ELAPSED_FRACTION, (float) ((double) elapsedTicks / (double) limitTicks));
        set(ObsLayout.GAME_LIMIT_FRACTION, 1.0f);
        set(ObsLayout.GAME_ARENA_TYPE, arenaTypeId);
    }

    /** Fills the crosshair block (offset 368, capacity 32). */
    public void buildCrosshair(PlayerEntity self) {
        var hit = self.raycast(4.5, 1.0f, false);
        set(ObsLayout.CROSSHAIR_PRESENT, hit.getType() == net.minecraft.util.hit.HitResult.Type.MISS ? 0.0f : 1.0f);
        set(ObsLayout.CROSSHAIR_DISTANCE, (float) self.getEyePos().distanceTo(hit.getPos()));
        if (hit instanceof net.minecraft.util.hit.EntityHitResult entityHit) {
            set(ObsLayout.CROSSHAIR_ENTITY_PRESENT, 1.0f);
            set(ObsLayout.CROSSHAIR_ENTITY_TYPE, net.minecraft.registry.Registries.ENTITY_TYPE.getRawId(entityHit.getEntity().getType()) / 1024.0f);
        } else if (hit instanceof net.minecraft.util.hit.BlockHitResult blockHit) {
            set(ObsLayout.CROSSHAIR_BLOCK_PRESENT, 1.0f);
            set(ObsLayout.CROSSHAIR_BLOCK_FACE, blockHit.getSide().ordinal());
        }
        set(ObsLayout.CROSSHAIR_BOW_CHARGE, 0.0f); // bow charge in UHC kit (M1+)
    }

    private void set(int index, float value) {
        if (index < 0 || index >= ObsLayout.SIZE) {
            throw new IllegalStateException("obs index out of range: " + index);
        }
        this.obs[index] = value;
    }
}
