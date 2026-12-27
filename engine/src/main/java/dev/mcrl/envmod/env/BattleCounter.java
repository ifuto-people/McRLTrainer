package dev.mcrl.envmod.env;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Persistent counter for the total number of duels fought.
 * Written to {@code battle_count.txt} in the run directory.
 */
public final class BattleCounter {
    private static final Path COUNTER_FILE = java.nio.file.Path.of("run", "battle_count.txt");

    public static long increment() {
        long current = read() + 1;
        try {
            Files.createDirectories(COUNTER_FILE.getParent());
            Files.writeString(COUNTER_FILE, String.valueOf(current), StandardOpenOption.CREATE, StandardOpenOption.WRITE);
        } catch (Exception ignored) {
        }
        return current;
    }

    public static long read() {
        try {
            if (Files.isRegularFile(COUNTER_FILE)) {
                return Long.parseLong(Files.readString(COUNTER_FILE).trim());
            }
        } catch (Exception ignored) {
        }
        return 0;
    }
}
