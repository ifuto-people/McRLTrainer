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
        this(runDir, "env_transitions.jsonl");
    }

    public TransitionWriter(Path runDir, String fileName) {
        try {
            Files.createDirectories(runDir);
        } catch (IOException ignored) {
        }
        this.outputPath = runDir.resolve(fileName);
        this.milestonePath = runDir.resolve("milestones.jsonl");
    }

    public Path outputPath() {
        return this.outputPath;
    }

    /** Writes one transition line for PPO. */
    public void writeTransition(float[] obs, int kitId, int[] actions,
                                double deltaYaw, double deltaPitch,
                                float reward, boolean done, long tick) {
        writeTransition(obs, kitId, actions, deltaYaw, deltaPitch, reward, done, false, tick,
            0.0, 0.0, 0.0, 0.0, 0.0, true);
    }

    /** Writes one transition with reward components for PPO and hacking monitors. */
    public void writeTransition(float[] obs, int kitId, int[] actions,
                                double deltaYaw, double deltaPitch,
                                double reward, boolean terminated, boolean truncated, long tick,
                                double term, double pbrs, double explore, double dealt, double taken) {
        writeTransition(obs, kitId, actions, deltaYaw, deltaPitch, reward, terminated, truncated, tick,
            term, pbrs, explore, dealt, taken, true);
    }

    /** Writes one transition. Frozen league opponents are stored with train=false. */
    public void writeTransition(float[] obs, int kitId, int[] actions,
                                double deltaYaw, double deltaPitch,
                                double reward, boolean terminated, boolean truncated, long tick,
                                double term, double pbrs, double explore, double dealt, double taken,
                                boolean train) {
        var sb = new StringBuilder(2200);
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
            .append(",\"reward\":").append(String.format(java.util.Locale.ROOT, "%.6f", reward))
            .append(",\"reward_term\":").append(String.format(java.util.Locale.ROOT, "%.6f", term))
            .append(",\"reward_pbrs\":").append(String.format(java.util.Locale.ROOT, "%.6f", pbrs))
            .append(",\"reward_explore\":").append(String.format(java.util.Locale.ROOT, "%.6f", explore))
            .append(",\"dealt\":").append(String.format(java.util.Locale.ROOT, "%.4f", dealt))
            .append(",\"taken\":").append(String.format(java.util.Locale.ROOT, "%.4f", taken))
            .append(",\"done\":").append(terminated)
            .append(",\"terminated\":").append(terminated)
            .append(",\"truncated\":").append(truncated)
            .append(",\"train\":").append(train)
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
