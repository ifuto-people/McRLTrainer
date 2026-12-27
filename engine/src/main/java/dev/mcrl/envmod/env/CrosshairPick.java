package dev.mcrl.envmod.env;

import net.minecraft.entity.Entity;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.entity.projectile.ProjectileUtil;
import net.minecraft.util.hit.BlockHitResult;
import net.minecraft.util.hit.EntityHitResult;
import net.minecraft.util.hit.HitResult;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Box;
import net.minecraft.util.math.Direction;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;

/**
 * Server-side copy of 1.21.1 {@code GameRenderer.findCrosshairTarget}.
 * Left click uses this pick: the entity under the crosshair, or a miss.
 */
public final class CrosshairPick {

    private CrosshairPick() {
    }

    public static HitResult pick(PlayerEntity player) {
        return pick(player, 1.0f);
    }

    public static HitResult pick(PlayerEntity player, float tickDelta) {
        double blockRange = player.getBlockInteractionRange();
        double entityRange = player.getEntityInteractionRange();
        double max = Math.max(blockRange, entityRange);
        double maxSq = MathHelper.square(max);
        Vec3d cameraPos = player.getCameraPosVec(tickDelta);
        HitResult blockHit = player.raycast(max, tickDelta, false);
        double blockHitSq = blockHit.getPos().squaredDistanceTo(cameraPos);
        if (blockHit.getType() != HitResult.Type.MISS) {
            maxSq = blockHitSq;
            max = Math.sqrt(maxSq);
        }
        Vec3d look = player.getRotationVec(tickDelta);
        Vec3d end = cameraPos.add(look.x * max, look.y * max, look.z * max);
        Box box = player.getBoundingBox().stretch(look.multiply(max)).expand(1.0, 1.0, 1.0);
        EntityHitResult entityHit = ProjectileUtil.raycast(
            player, cameraPos, end, box,
            entity -> !entity.isSpectator() && entity.canHit(),
            maxSq);
        if (entityHit != null && entityHit.getPos().squaredDistanceTo(cameraPos) < blockHitSq) {
            return ensureTargetInRange(entityHit, cameraPos, entityRange);
        }
        return ensureTargetInRange(blockHit, cameraPos, blockRange);
    }

    public static Entity targetedEntity(PlayerEntity player) {
        HitResult hit = pick(player);
        return hit instanceof EntityHitResult entityHit ? entityHit.getEntity() : null;
    }

    private static HitResult ensureTargetInRange(HitResult hit, Vec3d cameraPos, double range) {
        Vec3d pos = hit.getPos();
        if (pos.isInRange(cameraPos, range)) {
            return hit;
        }
        Direction facing = Direction.getFacing(pos.x - cameraPos.x, pos.y - cameraPos.y, pos.z - cameraPos.z);
        return BlockHitResult.createMissed(pos, facing, BlockPos.ofFloored(pos));
    }
}
