package dev.mcrl.envmod.env;

import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Writes environment transitions (obs + action + reward) to JSONL for PPO training.
 * Also tracks milestone events ("first time" achievements) for the dashboard.
 */
public final class TransitionWriter {

    private final Path outputPath;
    private final Path milestonePath;
    private final java.util.Set<String> achievedMilestones = java.util.concurrent.ConcurrentHashMap.newKeySet();

    public TransitionWriter(Path runDir) {
        try {
            Files.createDirectories(runDir);
        } catch (IOException ignored) {
        }
        this.outputPath = runDir.resolve("env_transitions.jsonl");
        this.milestonePath = runDir.resolve("milestones.jsonl");
    }

    /** Writes one transition line for PPO. */
    public void writeTransition(float[] obs, int kitId, int[] actions,
                                double deltaYaw, double deltaPitch,
                                float reward, boolean done, long tick) {
        var sb = new StringBuilder(2000);
        sb.append("{\"tick\":").append(tick)
            .append(",\"kit_id\":").append(kitId)
            .append(",\"obs\":[");
        for (int i = 0; i < obs.length; i++) {
            if (i > 0) {
                sb.append(",");
            }
            sb.append(String.format(java.util.Locale.ROOT, "%.4f", obs[i]));
        }
        sb.append("],\"actions\":{");
        for (int i = 0; i < actions.length; i++) {
            if (i > 0) {
                sb.append(",");
            }
            sb.append("\"a").append(i).append("\":").append(actions[i]);
        }
        sb.append("},\"dyaw\":").append(String.format(java.util.Locale.ROOT, "%.4f", deltaYaw))
            .append(",\"dpitch\":").append(String.format(java.util.Locale.ROOT, "%.4f", deltaPitch))
            .append(",\"reward\":").append(String.format(java.util.Locale.ROOT, "%.4f", reward))
            .append(",\"done\":").append(done)
            .append("}\n");
        try {
            Files.writeString(this.outputPath, sb.toString(), StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException error) {
            EnvModServerEntrypoint.LOGGER.error("[EnvMod] transition write failed: " + error.getMessage());
        }
    }

    /** Records a milestone (first-time achievement) for the dashboard. */
    public void milestone(String id, String description) {
        if (this.achievedMilestones.add(id)) {
            EnvModServerEntrypoint.LOGGER.info("[EnvMod] ★ MILESTONE: {} — {}", id, description);
            var line = "{\"id\":\"" + id + "\",\"desc\":\"" + description.replace("\"", "\\\"")
                + "\",\"ts\":" + System.currentTimeMillis() + "}\n";
            try {
                Files.writeString(this.milestonePath, line, StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (IOException ignored) {
            }
        }
    }

    /** Clears transitions for a new rollout. */
    public void startRollout() {
        try {
            Files.writeString(this.outputPath, "", StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);
        } catch (IOException ignored) {
        }
    }
}
