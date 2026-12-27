package dev.mcrl.envmod.env;

import dev.mcrl.envmod.platform.ArenaSnapshot;
import net.minecraft.entity.Entity;
import net.minecraft.entity.projectile.ProjectileEntity;
import net.minecraft.item.ItemStack;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Box;

import java.util.ArrayList;
import java.util.List;

/**
 * One arena environment: two virtual players, a captured region, and
 * reset semantics per spec §3.2 (blocks, entities, projectiles, kit state).
 * 1 arena = 1 server JVM = 1 world in M1.
 */
public final class ArenaEnv {

    public enum ArenaType {
        FLAT,
        HILL,
        PILLARS,
        WALLS
    }

    private final ServerWorld world;
    private final ArenaType type;
    private final ArenaSnapshot snapshot;
    private final List<dev.mcrl.envmod.player.VirtualPlayer> players = new ArrayList<>();
    private final BlockPos spawnA;
    private final BlockPos spawnB;
    private long resets;

    public ArenaEnv(ServerWorld world, ArenaType type, ArenaSnapshot snapshot,
                    BlockPos spawnA, BlockPos spawnB,
                    dev.mcrl.envmod.player.VirtualPlayer a, dev.mcrl.envmod.player.VirtualPlayer b) {
        this.world = world;
        this.type = type;
        this.snapshot = snapshot;
        this.spawnA = spawnA.toImmutable();
        this.spawnB = spawnB.toImmutable();
        this.players.add(a);
        this.players.add(b);
    }

    /** Full reset per spec §3.2. Must run on the server thread. */
    public void reset() {
        // 1. blocks
        this.snapshot.restore(this.world);
        // 2. non-player entities & projectiles in the region
        Box region = new Box(
            this.snapshot.minX() - 1, this.snapshot.minY() - 1, this.snapshot.minZ() - 1,
            this.snapshot.maxX() + 1, this.snapshot.maxY() + 1, this.snapshot.maxZ() + 1);
        List<Entity> doomed = this.world.getOtherEntities(null, region,
            entity -> !(entity instanceof ServerPlayerEntity));
        for (Entity entity : doomed) {
            entity.discard();
        }
        // 3. scheduled block/fluid ticks inside the region are left to expire; arena kits
        //    that create them (crystal) run in M3 — tracked in engine_audit.md.
        // 4. players: reposition, heal, clear kit state
        teleportPlayer(this.players.get(0).player(), this.spawnA, 0.0f);
        teleportPlayer(this.players.get(1).player(), this.spawnB, 180.0f);
        this.resets++;
    }

    private static void teleportPlayer(ServerPlayerEntity player, BlockPos pos, float yaw) {
        player.refreshPositionAndAngles(pos.getX() + 0.5, pos.getY(), pos.getZ() + 0.5, yaw, 0.0f);
        player.networkHandler.requestTeleport(
            pos.getX() + 0.5, pos.getY(), pos.getZ() + 0.5, yaw, 0.0f);
        player.networkHandler.syncWithPlayerPosition();
        player.joinInvulnerabilityTicks = 0;
        player.setHealth(player.getMaxHealth());
        player.getInventory().clear();
        player.extinguish();
        player.clearStatusEffects();
        player.setVelocity(net.minecraft.util.math.Vec3d.ZERO);
        player.fallDistance = 0.0f;
        player.getInventory().setStack(0, new ItemStack(net.minecraft.item.Items.DIAMOND_SWORD));
        player.getInventory().selectedSlot = 0;
    }

    public ServerWorld world() {
        return this.world;
    }

    public ArenaType type() {
        return this.type;
    }

    public ArenaSnapshot snapshot() {
        return this.snapshot;
    }

    public List<dev.mcrl.envmod.player.VirtualPlayer> players() {
        return this.players;
    }

    public long resets() {
        return this.resets;
    }
}
