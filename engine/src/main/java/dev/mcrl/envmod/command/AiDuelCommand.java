package dev.mcrl.envmod.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.env.ArenaEnv;
import dev.mcrl.envmod.env.CombatTechniqueTracker;
import dev.mcrl.envmod.env.ObsBuilder;
import dev.mcrl.envmod.env.ReplayRecorder;
import dev.mcrl.envmod.env.TransitionWriter;
import dev.mcrl.envmod.human.MotorLayer;
import dev.mcrl.envmod.infer.OnnxPolicy;
import dev.mcrl.envmod.kit.SwordKit;
import dev.mcrl.envmod.player.VirtualPlayer;
import dev.mcrl.envmod.tick.TickGate;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Vec3d;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;

/**
 * {@code /envmod ai <ticks> [arenas]}: parallel sword duels under the unthrottled tick gate.
 */
public final class AiDuelCommand {

    private static final int ARENA_SIZE = 60;
    private static final double SPAWN_DISTANCE = 5.0;
    private static final int DEFAULT_ARENAS = 4;
    private static final int ARENA_STRIDE = 80;
    private static volatile boolean batchRunning;

    private AiDuelCommand() {
    }

    public static void register(CommandDispatcher<ServerCommandSource> dispatcher) {
        dispatcher.register(CommandManager.literal("envmod")
            .requires(source -> source.hasPermissionLevel(2))
            .then(CommandManager.literal("ai")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(20, 24000))
                    .executes(context -> runAiDuel(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks"),
                        DEFAULT_ARENAS))
                    .then(CommandManager.argument("arenas", IntegerArgumentType.integer(1, 8))
                        .executes(context -> runAiDuel(
                            context.getSource(),
                            IntegerArgumentType.getInteger(context, "ticks"),
                            IntegerArgumentType.getInteger(context, "arenas")))))));
    }

    static int runImitate(ServerCommandSource source, int maxTicks, int arenas) {
        return runBatch(source, maxTicks, arenas, 1);
    }

    static int runDagger(ServerCommandSource source, int maxTicks, int arenas) {
        return runBatch(source, maxTicks, arenas, 2);
    }

    private static int runAiDuel(ServerCommandSource source, int maxTicks, int arenas) {
        return runBatch(source, maxTicks, arenas, 0);
    }

    private static int runBatch(ServerCommandSource source, int maxTicks, int arenas, int mode) {
        boolean imitate = mode == 1;
        boolean dagger = mode == 2;
        ServerWorld world = source.getServer().getOverworld();
        if (world == null) {
            source.sendError(Text.literal("overworld missing"));
            return 0;
        }
        if (batchRunning) {
            source.sendError(Text.literal("AI batch already running"));
            return 0;
        }

        Path policyPath = Path.of("policy_current.onnx");
        if (!imitate && !Files.exists(policyPath)) {
            policyPath = Path.of("policy_random.onnx");
        }
        if (!imitate && !Files.exists(policyPath)) {
            policyPath = Path.of("..", "runs", "m0", "policy_random.onnx");
        }
        if (!imitate && !Files.exists(policyPath)) {
            source.sendError(Text.literal("ONNX load failed: policy_current.onnx missing"));
            return 0;
        }

        clearVirtualPlayers(source);
        world.getGameRules().get(net.minecraft.world.GameRules.NATURAL_REGENERATION)
            .set(false, source.getServer());
        Path runDir = Path.of("run");
        try {
            Files.createDirectories(runDir);
            Files.deleteIfExists(runDir.resolve("rollout_done.txt"));
            Files.writeString(runDir.resolve("env_transitions.jsonl"), "", StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);
            Files.writeString(runDir.resolve("selfplay_results.jsonl"), "", StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);
        } catch (Exception ignored) {
        }

        List<Fight> fights = new ArrayList<>();
        MatchPlan plan = imitate || dagger ? MatchPlan.imitate(arenas) : MatchPlan.load(arenas);
        double spawnDistance = readSpawnDistance();
        EnvModServerEntrypoint.LOGGER.info("[EnvMod] AI batch spawn_distance={} mode={}", spawnDistance, mode);
        try {
            for (int i = 0; i < arenas; i++) {
                double gap = imitate || dagger ? 2.0 + (i % 4) * 1.4 : spawnDistance;
                fights.add(Fight.open(source, world, policyPath, maxTicks, i, plan.arena(i), gap, imitate, dagger));
            }
        } catch (Exception error) {
            source.sendError(Text.literal("AI batch start failed: " + error.getMessage()));
            for (Fight fight : fights) {
                fight.closePolicy();
            }
            return 0;
        }

        batchRunning = true;
        long started = System.nanoTime();
        int[] remaining = {fights.size()};
        TickGate.setPerTickTask(() -> {
            for (Fight fight : fights) {
                if (!fight.done) {
                    fight.tick();
                    if (fight.done) {
                        remaining[0]--;
                    }
                }
            }
            if (remaining[0] <= 0) {
                TickGate.setPerTickTask(null);
                TickGate.setUnthrottled(false);
                mergeTransitions(runDir, fights);
                double seconds = (System.nanoTime() - started) / 1_000_000_000.0;
                try {
                    Files.writeString(runDir.resolve("rollout_done.txt"),
                        fights.size() + " " + String.format(java.util.Locale.ROOT, "%.3f", seconds),
                        StandardCharsets.UTF_8);
                } catch (Exception ignored) {
                }
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] AI batch done: arenas={} ticks={} real={}s",
                    fights.size(), maxTicks, String.format(java.util.Locale.ROOT, "%.2f", seconds));
                for (Fight fight : fights) {
                    fight.closePolicy();
                }
                batchRunning = false;
            }
        });
        TickGate.setUnthrottled(true);
        EnvModServerEntrypoint.LOGGER.info(
            "[EnvMod] AI batch start: arenas={} ticks={} mode={} sword=locked", arenas, maxTicks, mode);
        return 1;
    }

    private static void clearVirtualPlayers(ServerCommandSource source) {
        List<ServerPlayerEntity> players = List.copyOf(source.getServer().getPlayerManager().getPlayerList());
        for (ServerPlayerEntity player : players) {
            String name = player.getName().getString();
            if (name.startsWith("AgentAI") || name.startsWith("HumanBot") || name.startsWith("Opponent")) {
                source.getServer().getNetworkIo().getConnections().remove(player.networkHandler.connection);
                source.getServer().getPlayerManager().remove(player);
            }
        }
        // A killed virtual player is saved at 0 HP. The next join reloads that data unless it is reset here.
        for (ServerPlayerEntity player : List.copyOf(source.getServer().getPlayerManager().getPlayerList())) {
            String name = player.getName().getString();
            if (name.startsWith("AgentAI") || name.startsWith("HumanBot") || name.startsWith("Opponent")) {
                revive(player);
            }
        }
    }

    private static void mergeTransitions(Path runDir, List<Fight> fights) {
        StringBuilder merged = new StringBuilder();
        for (Fight fight : fights) {
            try {
                if (Files.isRegularFile(fight.writer.outputPath())) {
                    merged.append(Files.readString(fight.writer.outputPath(), StandardCharsets.UTF_8));
                }
                if (fight.opponentWriter != null && Files.isRegularFile(fight.opponentWriter.outputPath())) {
                    merged.append(Files.readString(fight.opponentWriter.outputPath(), StandardCharsets.UTF_8));
                }
            } catch (Exception ignored) {
            }
        }
        try {
            Files.writeString(runDir.resolve("env_transitions.jsonl"), merged.toString(), StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING);
        } catch (Exception ignored) {
        }
    }

    /**
     * Curriculum spawn gap. Combat stays mouse + left click; only the starting distance changes.
     * Missing file keeps the default 5-block duel spawn.
     */
    private static double readSpawnDistance() {
        try {
            Path path = Path.of("run", "curriculum.json");
            if (!Files.isRegularFile(path)) {
                return SPAWN_DISTANCE;
            }
            JsonObject json = JsonParser.parseString(Files.readString(path, StandardCharsets.UTF_8)).getAsJsonObject();
            if (!json.has("spawn_distance")) {
                return SPAWN_DISTANCE;
            }
            double distance = json.get("spawn_distance").getAsDouble();
            if (distance >= 1.5 && distance <= 8.0) {
                return distance;
            }
        } catch (Exception ignored) {
        }
        return SPAWN_DISTANCE;
    }

    private static double readRewardAlpha() {
        try {
            Path path = Path.of("run", "reward_state.json");
            if (!Files.isRegularFile(path)) {
                return 1.0;
            }
            String json = Files.readString(path);
            int key = json.indexOf("\"alpha\"");
            if (key < 0) {
                return 1.0;
            }
            int colon = json.indexOf(':', key);
            int end = colon + 1;
            while (end < json.length() && " \t".indexOf(json.charAt(end)) >= 0) {
                end++;
            }
            int stop = end;
            while (stop < json.length() && "0123456789.+-eE".indexOf(json.charAt(stop)) >= 0) {
                stop++;
            }
            return Double.parseDouble(json.substring(end, stop));
        } catch (Exception ignored) {
            return 1.0;
        }
    }

    private static void revive(ServerPlayerEntity player) {
        player.setHealth(player.getMaxHealth());
        player.deathTime = 0;
        player.hurtTime = 0;
        player.extinguish();
        player.clearStatusEffects();
        player.setVelocity(Vec3d.ZERO);
        player.fallDistance = 0.0f;
        player.getInventory().selectedSlot = 0;
        // Virtual players do not advance the vanilla attack timer, so start each fight fully charged.
        ((dev.mcrl.envmod.mixin.LivingEntityAttackCooldownAccessor) player).envmod$setLastAttackedTicks(40);
    }

    private static final class MatchPlan {
        final List<ArenaMatch> arenas;

        private MatchPlan(List<ArenaMatch> arenas) {
            this.arenas = arenas;
        }

        ArenaMatch arena(int index) {
            return this.arenas.get(index);
        }

        static MatchPlan imitate(int arenas) {
            List<ArenaMatch> matches = new ArrayList<>();
            for (int i = 0; i < arenas; i++) {
                matches.add(new ArenaMatch("quantum", "quantum", 1, true));
            }
            return new MatchPlan(matches);
        }

        static MatchPlan load(int arenas) {
            List<ArenaMatch> matches = new ArrayList<>();
            Path path = Path.of("run", "selfplay_match.json");
            JsonArray planned = null;
            if (Files.isRegularFile(path)) {
                try {
                    JsonObject root = JsonParser.parseString(Files.readString(path)).getAsJsonObject();
                    planned = root.getAsJsonArray("arenas");
                } catch (Exception ignored) {
                    planned = null;
                }
            }
            for (int i = 0; i < arenas; i++) {
                String opponentPath = "policy_random.onnx";
                String opponentId = "current";
                int learnerSide = 1;
                boolean opponentTrainable = true;
                if (planned != null && i < planned.size()) {
                    JsonObject item = planned.get(i).getAsJsonObject();
                    if (item.has("opponent_path")) {
                        opponentPath = item.get("opponent_path").getAsString();
                    }
                    if (item.has("opponent_id")) {
                        opponentId = item.get("opponent_id").getAsString();
                    }
                    if (item.has("learner_side")) {
                        learnerSide = item.get("learner_side").getAsInt();
                    }
                    if (item.has("opponent_trainable")) {
                        opponentTrainable = item.get("opponent_trainable").getAsBoolean();
                    }
                }
                matches.add(new ArenaMatch(opponentPath, opponentId, learnerSide, opponentTrainable));
            }
            return new MatchPlan(matches);
        }
    }

    private record ArenaMatch(String opponentPath, String opponentId, int learnerSide, boolean opponentTrainable) {
    }

    private static final class Fight {
        final VirtualPlayer p1;
        final VirtualPlayer p2;
        final ArenaEnv env;
        final OnnxPolicy policy;
        final OnnxPolicy opponentPolicy;
        final dev.mcrl.envmod.kit.QuantumSwordTeacher learnerTeacher;
        final dev.mcrl.envmod.kit.QuantumSwordTeacher opponentTeacher;
        final ObsBuilder obsBuilder = new ObsBuilder(110.0, 70.0);
        final ObsBuilder opponentObsBuilder = new ObsBuilder(110.0, 70.0);
        final MotorLayer motor = new MotorLayer();
        final MotorLayer opponentMotor = new MotorLayer();
        final TransitionWriter writer;
        final TransitionWriter opponentWriter;
        final CombatTechniqueTracker techniqueTracker;
        final ReplayRecorder replay;
        final int maxTicks;
        final double rewardAlpha;
        final double originX;
        final int learnerSide;
        final String opponentId;
        final boolean opponentTrainable;
        final boolean dagger;
        long tickCount;
        boolean done;
        boolean hasDealtDamage;
        boolean learnerClickHit;

        private Fight(VirtualPlayer p1, VirtualPlayer p2, ArenaEnv env, OnnxPolicy policy, OnnxPolicy opponentPolicy,
                      dev.mcrl.envmod.kit.QuantumSwordTeacher learnerTeacher,
                      dev.mcrl.envmod.kit.QuantumSwordTeacher opponentTeacher,
                      TransitionWriter writer, TransitionWriter opponentWriter, ReplayRecorder replay,
                      int maxTicks, double originX, ArenaMatch match, boolean dagger) {
            this.dagger = dagger;
            this.p1 = p1;
            this.p2 = p2;
            this.env = env;
            this.policy = policy;
            this.opponentPolicy = opponentPolicy;
            this.learnerTeacher = learnerTeacher;
            this.opponentTeacher = opponentTeacher;
            this.writer = writer;
            this.opponentWriter = opponentWriter;
            this.techniqueTracker = new CombatTechniqueTracker(writer);
            this.replay = replay;
            this.maxTicks = maxTicks;
            this.rewardAlpha = readRewardAlpha();
            this.originX = originX;
            this.learnerSide = match.learnerSide();
            this.opponentId = match.opponentId();
            this.opponentTrainable = match.opponentTrainable();
        }

        static Fight open(ServerCommandSource source, ServerWorld world, Path policyPath,
                          int maxTicks, int index, ArenaMatch match, double spawnDistance, boolean imitate, boolean dagger) throws Exception {
            double originX = index * ARENA_STRIDE;
            double p1X = originX + 0.5;
            double p2X = originX + 0.5;
            double p1Z = -spawnDistance / 2.0 + 0.5;
            double p2Z = spawnDistance / 2.0 + 0.5;
            // 1.21 flat worlds start at y=-64. getTopY is the standing height, one above the surface block.
            world.getChunk((int) Math.floor(p1X) >> 4, (int) Math.floor(p1Z) >> 4);
            double y = world.getTopY(net.minecraft.world.Heightmap.Type.MOTION_BLOCKING_NO_LEAVES,
                (int) Math.floor(p1X), (int) Math.floor(p1Z));
            int groundY = (int) y - 1;
            VirtualPlayer p1 = VirtualPlayer.create(source.getServer(), world, "AgentAI" + index);
            VirtualPlayer p2 = VirtualPlayer.create(source.getServer(), world, "Opponent" + index);
            SwordKit.equip(p1.player());
            SwordKit.equip(p2.player());
            revive(p1.player());
            revive(p2.player());
            p1.player().refreshPositionAndAngles(p1X, y, p1Z, 0.0f, 0.0f);
            p2.player().refreshPositionAndAngles(p2X, y, p2Z, 180.0f, 0.0f);
            p1.player().setHeadYaw(0.0f);
            p2.player().setHeadYaw(180.0f);
            p1.player().prevHeadYaw = 0.0f;
            p2.player().prevHeadYaw = 180.0f;
            p1.player().setBodyYaw(0.0f);
            p2.player().setBodyYaw(180.0f);
            p1.handler().requestTeleport(p1X, y, p1Z, 0.0f, 0.0f);
            p2.handler().requestTeleport(p2X, y, p2Z, 180.0f, 0.0f);
            p1.handler().syncWithPlayerPosition();
            p2.handler().syncWithPlayerPosition();
            p1.player().joinInvulnerabilityTicks = 0;
            p2.player().joinInvulnerabilityTicks = 0;
            p1.player().random = net.minecraft.util.math.random.Random.create(0xA11CE + index);
            p2.player().random = net.minecraft.util.math.random.Random.create(0xB0B5E + index);

            int half = ARENA_SIZE / 2;
            int minX = (int) originX - half;
            int maxX = (int) originX + half;
            var snapshot = dev.mcrl.envmod.platform.ArenaSnapshot.capture(
                world, new BlockPos(minX, 0, -half), new BlockPos(maxX, 16, half));
            long battleNumber = dev.mcrl.envmod.env.BattleCounter.increment();
            ArenaEnv env = new ArenaEnv(world, ArenaEnv.ArenaType.FLAT, snapshot,
                new BlockPos((int) p1X, groundY, (int) p1Z),
                new BlockPos((int) p2X, groundY, (int) p2Z),
                p1, p2);
            EnvModServerEntrypoint.LOGGER.info("[EnvMod] battle #{} started arena={}", battleNumber, index);

            boolean learnerTeacher = imitate || dagger;
            boolean opponentTeacher = imitate || dagger || "quantum".equals(match.opponentId());
            OnnxPolicy policy = null;
            OnnxPolicy opponentPolicy = null;
            if (!imitate) {
                policy = new OnnxPolicy(policyPath);
                policy.resetHidden();
            }
            if (!opponentTeacher) {
                Path opponentPath = Path.of(match.opponentPath());
                if (!Files.isRegularFile(opponentPath)) {
                    opponentPath = policyPath;
                }
                opponentPolicy = new OnnxPolicy(opponentPath);
                opponentPolicy.resetHidden();
            }
            TransitionWriter writer = new TransitionWriter(Path.of("run"), "env_transitions_" + index + ".jsonl");
            writer.startRollout();
            TransitionWriter opponentWriter = null;
            if (match.opponentTrainable()) {
                opponentWriter = new TransitionWriter(Path.of("run"), "env_transitions_" + index + "_b.jsonl");
                opponentWriter.startRollout();
            }
            ReplayRecorder replay = new ReplayRecorder(System.currentTimeMillis() % 100000 + index, "sword", "flat");
            replay.addPlayer(p1);
            replay.addPlayer(p2);
            EnvModServerEntrypoint.LOGGER.info(
                "[EnvMod] AI duel start: ticks={} arena={} originX={} selfplay opponent={} learnerSide={}",
                maxTicks, index, originX, match.opponentId(), match.learnerSide());
            return new Fight(p1, p2, env, policy, opponentPolicy,
                learnerTeacher ? new dev.mcrl.envmod.kit.QuantumSwordTeacher() : null,
                opponentTeacher ? new dev.mcrl.envmod.kit.QuantumSwordTeacher() : null,
                writer, opponentWriter, replay,
                maxTicks, originX, match, dagger);
        }

        void tick() {
            VirtualPlayer learner = this.learnerSide == 1 ? this.p1 : this.p2;
            VirtualPlayer opponent = this.learnerSide == 1 ? this.p2 : this.p1;
            float learnerHp = learner.player().getHealth();
            float opponentHp = opponent.player().getHealth();

            float[] learnerObs = observe(this.obsBuilder, learner.player(), opponent.player());
            OnnxPolicy.PolicyOutput learnerLabel = this.learnerTeacher != null
                ? this.learnerTeacher.act(learner.player(), opponent.player())
                : null;
            OnnxPolicy.PolicyOutput learnerOut = this.dagger || this.learnerTeacher == null
                ? this.policy.infer(learnerObs, 0, true)
                : learnerLabel;
            float[] opponentObs = observe(this.opponentObsBuilder, opponent.player(), learner.player());
            OnnxPolicy.PolicyOutput opponentOut = this.opponentTeacher != null
                ? this.opponentTeacher.act(opponent.player(), learner.player())
                : this.opponentPolicy.infer(opponentObs, 0, false);

            var p1Cooldown = (dev.mcrl.envmod.mixin.LivingEntityAttackCooldownAccessor) this.p1.player();
            var p2Cooldown = (dev.mcrl.envmod.mixin.LivingEntityAttackCooldownAccessor) this.p2.player();
            p1Cooldown.envmod$setLastAttackedTicks(p1Cooldown.envmod$getLastAttackedTicks() + 1);
            p2Cooldown.envmod$setLastAttackedTicks(p2Cooldown.envmod$getLastAttackedTicks() + 1);

            // Both policies act from the same pre-tick state. Swing order alternates so neither side always hits first.
            if ((this.tickCount & 1L) == 0L) {
                this.learnerClickHit = dev.mcrl.envmod.kit.CombatActions.apply(
                    learner, opponent, learnerOut, this.motor, this.tickCount);
                dev.mcrl.envmod.kit.CombatActions.apply(opponent, learner, opponentOut, this.opponentMotor, this.tickCount);
            } else {
                dev.mcrl.envmod.kit.CombatActions.apply(opponent, learner, opponentOut, this.opponentMotor, this.tickCount);
                this.learnerClickHit = dev.mcrl.envmod.kit.CombatActions.apply(
                    learner, opponent, learnerOut, this.motor, this.tickCount);
            }
            this.p1.player().getInventory().selectedSlot = 0;
            this.p2.player().getInventory().selectedSlot = 0;

            float learnerHp2 = learner.player().getHealth();
            float opponentHp2 = opponent.player().getHealth();
            float dealt = Math.max(0.0f, opponentHp - opponentHp2);
            float taken = Math.max(0.0f, learnerHp - learnerHp2);
            double dist = Math.sqrt(learner.player().getPos().squaredDistanceTo(opponent.player().getPos()));
            boolean dead = learnerHp2 <= 0.0f || opponentHp2 <= 0.0f;
            boolean timeout = this.tickCount + 1 >= this.maxTicks;
            boolean episodeDone = dead || timeout;
            var learnerReward = dev.mcrl.envmod.env.SwordReward.step(
                learnerHp, opponentHp, learnerHp2, opponentHp2, dealt, taken, episodeDone, this.rewardAlpha);
            var opponentReward = dev.mcrl.envmod.env.SwordReward.step(
                opponentHp, learnerHp, opponentHp2, learnerHp2, taken, dealt, episodeDone, this.rewardAlpha);

            int[] learnerActions = learnerOut.categoricalActions();
            int moveX = dev.mcrl.envmod.kit.CombatActions.moveX(learnerActions);
            int moveZ = dev.mcrl.envmod.kit.CombatActions.moveZ(learnerActions);
            boolean lmb = learnerActions.length > 3 && learnerActions[3] == 1;
            if (dist < 20.0) {
                this.writer.milestone("approach", "初めて敵に近づいた！");
            }
            if (this.learnerClickHit) {
                this.writer.milestone("attack", "初めて攻撃した！");
            }
            if (dealt > 0.0f) {
                this.hasDealtDamage = true;
                this.writer.milestone("damage", "初めてダメージを与えた！");
            }
            if (taken > 0.0f) {
                this.writer.milestone("hurt", "初めてダメージを受けた");
            }
            this.techniqueTracker.onUpdate(this.tickCount, learner.player(),
                moveZ > 0 ? 1.0f : 0.0f, moveX, lmb, dealt > 0.0f,
                taken > 0.0f, dealt > 0.0f, dist);
            if (opponentHp2 <= 0.0f) {
                this.writer.milestone("kill", "初めてキルを取った！！");
            }

            OnnxPolicy.PolicyOutput recorded = this.dagger && learnerLabel != null ? learnerLabel : learnerOut;
            this.writer.writeTransition(learnerObs, 0, recorded.categoricalActions(),
                recorded.deltaYaw(), recorded.deltaPitch(), learnerReward.total(),
                episodeDone, false, this.tickCount,
                learnerReward.term(), learnerReward.pbrs(), learnerReward.explore(), dealt, taken, true);
            if (this.opponentWriter != null) {
                this.opponentWriter.writeTransition(opponentObs, 0, opponentOut.categoricalActions(),
                    opponentOut.deltaYaw(), opponentOut.deltaPitch(), opponentReward.total(),
                    episodeDone, false, this.tickCount,
                    opponentReward.term(), opponentReward.pbrs(), opponentReward.explore(), taken, dealt, true);
            }
            this.replay.capture(this.tickCount, this.env.players(), new String[]{"learner", "opponent"});
            this.tickCount++;

            if (this.tickCount % 200 == 0) {
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] AI duel t={} originX={} learner hp={} opponent hp={} dist={}",
                    this.tickCount, this.originX,
                    String.format(java.util.Locale.ROOT, "%.1f", learner.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", opponent.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.2f", dist));
            }

            if (this.tickCount >= this.maxTicks
                || learner.player().getHealth() <= 0.0f || opponent.player().getHealth() <= 0.0f) {
                this.done = true;
                Path replayPath = this.replay.save(Path.of("."));
                boolean learnerDead = learner.player().getHealth() <= 0.0f;
                boolean opponentDead = opponent.player().getHealth() <= 0.0f;
                String winner = learnerDead && opponentDead ? "draw"
                    : learnerDead ? "opponent"
                    : opponentDead ? "learner" : "timeout";
                writeResult(winner);
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] AI duel done: t={} winner={} opponent={} learner hp={} opponent hp={} replay={} frames={}",
                    this.tickCount, winner, this.opponentId,
                    String.format(java.util.Locale.ROOT, "%.1f", learner.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", opponent.player().getHealth()),
                    replayPath != null ? replayPath.getFileName() : "FAILED",
                    this.replay.frameCount());
            }
        }

        private float[] observe(ObsBuilder builder, ServerPlayerEntity self, ServerPlayerEntity enemy) {
            builder.reset();
            builder.buildSelf(self);
            builder.buildEnemy(self, enemy, true);
            builder.buildTerrain(self, this.env.world());
            builder.buildGame(this.tickCount, this.maxTicks, 0);
            builder.buildCrosshair(self);
            builder.analyze();
            return builder.obs().clone();
        }

        private void writeResult(String winner) {
            String line = "{\"opponent_id\":\"" + this.opponentId + "\",\"winner\":\"" + winner
                + "\",\"learner_side\":" + this.learnerSide + "}\n";
            try {
                Files.writeString(Path.of("run", "selfplay_results.jsonl"), line, StandardCharsets.UTF_8,
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } catch (Exception ignored) {
            }
        }

        void closePolicy() {
            if (this.policy != null) {
                this.policy.close();
            }
            if (this.opponentPolicy != null) {
                this.opponentPolicy.close();
            }
        }
    }
}
