package dev.mcrl.envmod.platform;

import net.minecraft.block.BlockState;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.math.BlockPos;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Snapshot / restore of a square arena region. 1 arena = 1 world in M1, so "reset"
 * = restore every block + drop non-player entities + clear scheduled ticks.
 * Blocks are captured as live {@link BlockState} references (vanilla immutable states),
 * no string round-trip needed.
 */
public final class ArenaSnapshot {

    private record Entry(int x, int y, int z, BlockState state) {
    }

    private final List<Entry> blocks = new ArrayList<>();
    private final Map<String, Integer> paletteCounts = new LinkedHashMap<>();
    private final int minX;
    private final int minY;
    private final int minZ;
    private final int maxX;
    private final int maxY;
    private final int maxZ;

    private ArenaSnapshot(int minX, int minY, int minZ, int maxX, int maxY, int maxZ) {
        this.minX = minX;
        this.minY = minY;
        this.minZ = minZ;
        this.maxX = maxX;
        this.maxY = maxY;
        this.maxZ = maxZ;
    }

    /** Captures the region inclusive of both corners. Must run on the server thread. */
    public static ArenaSnapshot capture(ServerWorld world, BlockPos a, BlockPos b) {
        int minX = Math.min(a.getX(), b.getX());
        int minY = Math.min(a.getY(), b.getY());
        int minZ = Math.min(a.getZ(), b.getZ());
        int maxX = Math.max(a.getX(), b.getX());
        int maxY = Math.max(a.getY(), b.getY());
        int maxZ = Math.max(a.getZ(), b.getZ());
        ArenaSnapshot snapshot = new ArenaSnapshot(minX, minY, minZ, maxX, maxY, maxZ);
        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    BlockState state = world.getBlockState(new BlockPos(x, y, z));
                    snapshot.blocks.add(new Entry(x, y, z, state));
                    snapshot.paletteCounts.merge(state.getBlock().toString(), 1, Integer::sum);
                }
            }
        }
        return snapshot;
    }

    /** Restores every block. Returns how many blocks were restored. */
    public int restore(ServerWorld world) {
        int restored = 0;
        for (Entry entry : this.blocks) {
            world.setBlockState(new BlockPos(entry.x(), entry.y(), entry.z()), entry.state(), 0);
            restored++;
        }
        return restored;
    }

    public int size() {
        return this.blocks.size();
    }

    public Map<String, Integer> paletteCounts() {
        return this.paletteCounts;
    }

    public int minX() {
        return this.minX;
    }

    public int minY() {
        return this.minY;
    }

    public int minZ() {
        return this.minZ;
    }

    public int maxX() {
        return this.maxX;
    }

    public int maxY() {
        return this.maxY;
    }

    public int maxZ() {
        return this.maxZ;
    }
}
