package dev.mcrl.envmod.perf;

import com.sun.management.OperatingSystemMXBean;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;

import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.List;

/**
 * Hardware / version probe: writes one JSON line to {@code <run>/sys_metrics.jsonl}
 * at boot. Paths are relative to the server run dir (portability, spec §12.2).
 */
public final class HardwareProbe {

    private HardwareProbe() {
    }

    public static void probeAndRecord(Path runDir) {
        try {
            Files.createDirectories(runDir);
            Path out = runDir.resolve("sys_metrics.jsonl");
            String json = probeJson();
            Files.writeString(out, json + "\n", StandardCharsets.UTF_8);
            EnvModServerEntrypoint.LOGGER.info("[EnvMod] hardware probe -> {}", out);
        } catch (IOException error) {
            EnvModServerEntrypoint.LOGGER.error("[EnvMod] hardware probe failed: " + error.getMessage());
        }
    }

    static String probeJson() {
        OperatingSystemMXBean os = (OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();
        Runtime runtime = Runtime.getRuntime();
        List<String> jvmFlags = ManagementFactory.getRuntimeMXBean().getInputArguments();
        return "{"
            + "\"type\":\"hardware_probe\","
            + "\"ts\":" + System.currentTimeMillis() + ","
            + "\"os\":\"" + escape(System.getProperty("os.name")) + "\","
            + "\"os_version\":\"" + escape(System.getProperty("os.version")) + "\","
            + "\"arch\":\"" + escape(System.getProperty("os.arch")) + "\","
            + "\"cpu_cores\":" + Runtime.getRuntime().availableProcessors() + ","
            + "\"cpu_load_avg\":" + String.format(java.util.Locale.ROOT, "%.3f", os.getSystemLoadAverage()) + ","
            + "\"ram_total_mb\":" + (os.getTotalMemorySize() >> 20) + ","
            + "\"jvm\":\"" + escape(System.getProperty("java.vm.name") + " " + System.getProperty("java.version")) + "\","
            + "\"jvm_flags\":\"" + escape(String.join(" ", jvmFlags)) + "\","
            + "\"heap_max_mb\":" + (runtime.maxMemory() >> 20) + ","
            + "\"minecraft\":\"1.21.1\","
            + "\"envmod\":\"0.1.0\""
            + "}";
    }

    private static String escape(String raw) {
        return raw == null ? "" : raw.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    /** SHA-256 of a file, used for mod/template locks. */
    public static String sha256(Path file) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hash = digest.digest(Files.readAllBytes(file));
            StringBuilder hex = new StringBuilder();
            for (byte b : hash) {
                hex.append(String.format("%02x", b));
            }
            return hex.toString();
        } catch (Exception error) {
            return "unavailable";
        }
    }
}
