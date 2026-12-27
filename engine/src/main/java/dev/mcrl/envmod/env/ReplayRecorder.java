package dev.mcrl.envmod.env;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.player.VirtualPlayer;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.GZIPOutputStream;

/**
 * Records a duel tick-by-tick and saves it as {@code .mcpr} (gzipped JSON).
 * Playback convention: fixed 20 ticks per second (vanilla TPS) — "tick20判定".
 * The first match of a session is always recorded (user requirement).
 */
public final class ReplayRecorder {

    private static final int TICK_RATE = 20;
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().disableHtmlEscaping().create();

    private final String kitId;
    private final String arenaType;
    private final List<String> playerNames = new ArrayList<>();
    private final List<Frame> frames = new ArrayList<>();
    private final long matchId;

    private record Frame(long tick, double[][] pos, float[][] rot, float[] hp, String[] input) {
    }

    public ReplayRecorder(long matchId, String kitId, String arenaType) {
        this.matchId = matchId;
        this.kitId = kitId;
        this.arenaType = arenaType;
    }

    public void addPlayer(VirtualPlayer player) {
        this.playerNames.add(player.player().getGameProfile().getName());
    }

    /** Called once per virtual tick from the env step loop. */
    public void capture(long tick, List<VirtualPlayer> players, String[] lastInputs) {
        double[][] pos = new double[players.size()][3];
        float[][] rot = new float[players.size()][2];
        float[] hp = new float[players.size()];
        for (int i = 0; i < players.size(); i++) {
            var p = players.get(i).player();
            pos[i][0] = p.getX();
            pos[i][1] = p.getY();
            pos[i][2] = p.getZ();
            rot[i][0] = p.getYaw();
            rot[i][1] = p.getPitch();
            hp[i] = p.getHealth();
        }
        this.frames.add(new Frame(tick, pos, rot, hp, lastInputs.clone()));
    }

    /** Writes {@code <run>/replays/match_<id>.mcpr}. Returns the path or null on failure. */
    public Path save(Path runDir) {
        var payload = new java.util.LinkedHashMap<String, Object>();
        payload.put("format", "mcpr");
        payload.put("version", 1);
        payload.put("tick_rate", TICK_RATE);
        payload.put("match_id", this.matchId);
        payload.put("kit_id", this.kitId);
        payload.put("arena_type", this.arenaType);
        payload.put("players", this.playerNames);
        payload.put("frames", this.frames);
        try {
            Path dir = runDir.resolve("replays");
            Files.createDirectories(dir);
            Path out = dir.resolve("match_" + this.matchId + ".mcpr");
            try (GZIPOutputStream gzip = new GZIPOutputStream(Files.newOutputStream(out))) {
                gzip.write(GSON.toJson(payload).getBytes(StandardCharsets.UTF_8));
            }
            EnvModServerEntrypoint.LOGGER.info("[EnvMod] replay saved: {} ({} frames, tick_rate={})",
                out, this.frames.size(), TICK_RATE);
            return out;
        } catch (IOException error) {
            EnvModServerEntrypoint.LOGGER.error("[EnvMod] replay save failed: " + error.getMessage());
            return null;
        }
    }

    public int frameCount() {
        return this.frames.size();
    }
}
