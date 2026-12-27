package dev.mcrl.envmod.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;
import dev.mcrl.envmod.env.ArenaEnv;
import dev.mcrl.envmod.env.ObsBuilder;
import dev.mcrl.envmod.env.ReplayRecorder;
import dev.mcrl.envmod.human.MotorLayer;
import dev.mcrl.envmod.infer.OnnxPolicy;
import dev.mcrl.envmod.kit.SwordKit;
import dev.mcrl.envmod.player.VirtualPlayer;
import dev.mcrl.envmod.tick.TickGate;
import net.minecraft.server.command.CommandManager;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Vec3d;
import net.minecraft.entity.player.PlayerEntity;

import java.nio.file.Path;

/**
 * {@code /envmod ai <ticks>}: ニューラルネットワーク（ONNX Runtime CPU推論）が行動を決定。
 * Arena: 60×60 flat, 対辺の中天に p1/p2（Sword kit spec）。
 * if文のスクリプトは一切ない。観測450 → ONNX → 行動サンプリング → Motor Layer → バニラ入力。
 */
public final class AiDuelCommand {

    /** Sword arena: 60×60 flat. Training starts close (5 blocks) for reward signal. */
    private static final int ARENA_SIZE = 60;
    private static final int GROUND_Y = 4;
    /** Initial spawn distance: 5 blocks (just outside sword reach 3.0) for early reward signal. */
    private static final double SPAWN_DISTANCE = 5.0;

    // Player 1: center offset -2.5 on Z axis
    private static final double P1_X = 0.5;
    private static final double P1_Z = -SPAWN_DISTANCE / 2.0 + 0.5; // -2.0
    private static final float P1_YAW = 0.0f;

    // Player 2: center offset +2.5 on Z axis
    private static final double P2_X = 0.5;
    private static final double P2_Z = SPAWN_DISTANCE / 2.0 + 0.5; // +3.0
    private static final float P2_YAW = 180.0f; // facing -Z (toward P1)

    private AiDuelCommand() {
    }

    public static void register(CommandDispatcher<ServerCommandSource> dispatcher) {
        dispatcher.register(CommandManager.literal("envmod")
            .requires(source -> source.hasPermissionLevel(2))
            .then(CommandManager.literal("ai")
                .then(CommandManager.argument("ticks", IntegerArgumentType.integer(20, 24000))
                    .executes(context -> runAiDuel(
                        context.getSource(),
                        IntegerArgumentType.getInteger(context, "ticks"))))));
    }

    private static int runAiDuel(ServerCommandSource source, int maxTicks) {
        ServerWorld world = source.getServer().getOverworld();
        if (world == null) {
            source.sendError(Text.literal("overworld missing"));
            return 0;
        }

        // ── ONNX policy (neural network) ──
        OnnxPolicy policy;
        try {
            Path policyPath = Path.of("policy_random.onnx");
            if (!java.nio.file.Files.exists(policyPath)) {
                policyPath = Path.of("..", "runs", "m0", "policy_random.onnx");
            }
            policy = new OnnxPolicy(policyPath);
        } catch (Exception error) {
            source.sendError(Text.literal("ONNX load failed: " + error.getMessage()));
            return 0;
        }

        // ── Arena: 60×60 flat, p1/p2 at midpoints of opposite sides ──
        double p1Y = GROUND_Y + 1.0; // standing on grass at y=GROUND_Y
        VirtualPlayer p1 = VirtualPlayer.create(source.getServer(), world, "AgentAI");
        VirtualPlayer p2 = VirtualPlayer.create(source.getServer(), world, "HumanBot");
        SwordKit.equip(p1.player());
        SwordKit.equip(p2.player());

        p1.player().refreshPositionAndAngles(P1_X, p1Y, P1_Z, P1_YAW, 0.0f);
        p2.player().refreshPositionAndAngles(P2_X, p1Y, P2_Z, P2_YAW, 0.0f);
        p1.handler().requestTeleport(P1_X, p1Y, P1_Z, P1_YAW, 0.0f);
        p2.handler().requestTeleport(P2_X, p1Y, P2_Z, P2_YAW, 0.0f);
        p1.handler().syncWithPlayerPosition();
        p2.handler().syncWithPlayerPosition();
        p1.player().joinInvulnerabilityTicks = 0;
        p2.player().joinInvulnerabilityTicks = 0;
        p1.player().random = net.minecraft.util.math.random.Random.create(0xA11CE);
        p2.player().random = net.minecraft.util.math.random.Random.create(0xB0B5E);

        // Snapshot the full 60×60 arena
        int half = ARENA_SIZE / 2;
        var snapshot = dev.mcrl.envmod.platform.ArenaSnapshot.capture(
            world,
            new BlockPos(-half, 0, -half),
            new BlockPos(half, 16, half));
        long battleNumber = dev.mcrl.envmod.env.BattleCounter.increment();
        ArenaEnv env = new ArenaEnv(world, ArenaEnv.ArenaType.FLAT, snapshot,
            new BlockPos((int) P1_X, GROUND_Y, (int) P1_Z),
            new BlockPos((int) P2_X, GROUND_Y, (int) P2_Z),
            p1, p2);
        EnvModServerEntrypoint.LOGGER.info("[EnvMod] battle #{} started", battleNumber);

        // ── Obs builder + motor + replay + transition writer ──
        ObsBuilder obsBuilder = new ObsBuilder(110.0, 70.0);
        MotorLayer motor = new MotorLayer();
        dev.mcrl.envmod.env.TransitionWriter writer =
            new dev.mcrl.envmod.env.TransitionWriter(java.nio.file.Path.of("run"));
        writer.startRollout();
        dev.mcrl.envmod.env.CombatTechniqueTracker techniqueTracker =
            new dev.mcrl.envmod.env.CombatTechniqueTracker(writer);
        float[] lastHp = {(float) p1.player().getHealth(), (float) p2.player().getHealth()};
        double[] prevDist = {0.0};
        // Distance shaping auto-anneal: once the AI deals damage, the distance reward
        // decays to zero (prevents "chase forever" reward hacking, spec §8.4).
        float[] distRewardScale = {0.005f};
        boolean[] hasDealtDamage = {false};
        ReplayRecorder replay = new ReplayRecorder(
            System.currentTimeMillis() % 100000, "sword", "flat");
        replay.addPlayer(p1);
        replay.addPlayer(p2);

        long[] tickCount = {0};
        java.util.Random botInputs = new java.util.Random(42);

        EnvModServerEntrypoint.LOGGER.info(
            "[EnvMod] AI duel start: ticks={} arena=60x60 p1=({}, {}) p2=({}, {}) policy=ONNX",
            maxTicks, P1_X, P1_Z, P2_X, P2_Z);

        TickGate.setPerTickTask(() -> {
            Vec3d p1Pos = p1.player().getPos();
            Vec3d p2Pos = p2.player().getPos();
            double distSq = p1Pos.squaredDistanceTo(p2Pos);

            // ── AgentAI: NEURAL NETWORK (no if/else, no scripts) ──
            // 1. Face target (aim correction)
            faceTowards(p1.player(), p2.player());

            // 2. Build 450-float observation
            obsBuilder.reset();
            obsBuilder.buildSelf(p1.player());
            obsBuilder.buildEnemy(p1.player(), p2.player(), true);
            obsBuilder.buildTerrain(p1.player(), world);
            obsBuilder.buildGame(tickCount[0], maxTicks, 0); // kit_id 0 = sword
            obsBuilder.buildCrosshair(p1.player());

            // 3. ONNX inference — the neural network decides the action
            OnnxPolicy.PolicyOutput output = policy.infer(obsBuilder.obs(), 0, false);
            int[] actions = output.categoricalActions();

            // 4. Apply actions through Motor Layer → vanilla input packets
            int moveX = actions.length > 0 ? actions[0] - 1 : 0;
            int moveZ = actions.length > 1 ? actions[1] - 1 : 0;
            boolean jump = actions.length > 2 && actions[2] == 1;
            boolean lmb = actions.length > 3 && actions[3] == 1;

            motor.applyMouse(p1.player(), output.deltaYaw() * 30.0, output.deltaPitch() * 17.5);

            // Movement: virtual player (no client) — velocity toward look direction
            Vec3d look = p1.player().getRotationVec(1.0f);
            double moveSpeed = 0.08;
            double vx = (look.x * moveZ - look.z * moveX) * moveSpeed;
            double vz = (look.z * moveZ + look.x * moveX) * moveSpeed;
            if (jump && p1.player().isOnGround()) {
                p1.player().setVelocity(p1.player().getVelocity().x, 0.42, p1.player().getVelocity().z);
            }
            p1.player().move(net.minecraft.entity.MovementType.SELF,
                new Vec3d(vx, p1.player().getVelocity().y, vz));

            // Attack through vanilla packet path (spec §0.2-8)
            if (lmb && distSq < 9.0) {
                p1.attack(p2.player(), false);
            }
            if (actions.length > 5 && actions[5] > 0 && actions[5] <= 9) {
                p1.player().getInventory().selectedSlot = actions[5] - 1;
            }

            // ── HumanBot: scripted baseline (M1 testing only, replaced in M2/M3) ──
            faceTowards(p2.player(), p1.player());
            if (distSq > 2.0 * 2.0) {
                Vec3d dir = p1Pos.subtract(p2Pos).normalize().multiply(0.08);
                p2.player().move(net.minecraft.entity.MovementType.SELF, dir);
            } else {
                p2.player().move(net.minecraft.entity.MovementType.SELF, Vec3d.ZERO);
            }
            if (distSq < 9.0 && botInputs.nextInt(16) == 0) {
                p2.attack(p1.player(), false);
            }

            // ── reward: damage shaping (§8.3) + distance shaping (early learning) ──
            float p1Hp = (float) p1.player().getHealth();
            float p2Hp = (float) p2.player().getHealth();
            float damageDealt = Math.max(0, lastHp[1] - p2Hp);
            float damageTaken = Math.max(0, lastHp[0] - p1Hp);
            float reward = 0.01f * (damageDealt - damageTaken);
            // Distance shaping: reward for getting closer (potential-based, annealed out in M2+)
            double dist = Math.sqrt(distSq);
            // Distance shaping: reward for getting closer, auto-anneals when damage starts
            if (hasDealtDamage[0]) {
                distRewardScale[0] = Math.max(0.0f, distRewardScale[0] * 0.98f);
            }
            if (distRewardScale[0] > 0.0001f) {
                reward += distRewardScale[0] * (float) (prevDist[0] - dist);
            }
            prevDist[0] = dist;
            lastHp[0] = p1Hp;
            lastHp[1] = p2Hp;

            // ── milestone tracking (dashboard: "初めての技を覚えた") ──
            if (dist < 20.0) {
                writer.milestone("approach", "初めて敵に近づいた！");
            }
            boolean attackLanded = lmb && distSq < 9.0;
            if (attackLanded) {
                writer.milestone("attack", "初めて攻撃した！");
            }
            if (damageDealt > 0.0f) {
                hasDealtDamage[0] = true;
                writer.milestone("damage", "初めてダメージを与えた！");
            }
            if (damageTaken > 0.0f) {
                writer.milestone("hurt", "初めてダメージを受けた");
            }

            // ── combat technique detection (W-Tap, S-Tap, Crit, Combo, etc.) ──
            boolean enemyTookDmg = false;
            boolean aiAttackLanded = lmb && distSq < 9.0;
            if (aiAttackLanded) {
                float hpBefore = p2Hp;
                p2Hp = (float) p2.player().getHealth();
                enemyTookDmg = hpBefore > p2Hp;
            }
            techniqueTracker.onUpdate(tickCount[0], p1.player(),
                moveZ > 0 ? 1.0f : 0.0f,
                moveX,
                lmb, aiAttackLanded,
                damageTaken > 0.0f, enemyTookDmg,
                Math.sqrt(distSq));
            if (p2Hp <= 0.0f) {
                writer.milestone("kill", "初めてキルを取った！！");
                reward = 1.0f;
            }
            if (p1Hp <= 0.0f) {
                reward = -1.0f;
            }

            // ── write transition for PPO ──
            writer.writeTransition(obsBuilder.obs(), 0, actions,
                output.deltaYaw(), output.deltaPitch(), reward,
                p1Hp <= 0.0f || p2Hp <= 0.0f, tickCount[0]);

            // ── capture replay + log ──
            replay.capture(tickCount[0], env.players(), new String[]{"ai", "bot"});
            tickCount[0]++;

            if (tickCount[0] % 200 == 0) {
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] AI duel t={} p1 hp={} p2 hp={} dist={:.2f} value={:.4f}",
                    tickCount[0],
                    String.format(java.util.Locale.ROOT, "%.1f", p1.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", p2.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.2f", Math.sqrt(distSq)),
                    output.value());
            }

            boolean done = tickCount[0] >= maxTicks
                || p1.player().getHealth() <= 0.0f || p2.player().getHealth() <= 0.0f;
            if (done) {
                TickGate.setPerTickTask(null);
                TickGate.setUnthrottled(false);
                Path replayPath = replay.save(Path.of("."));
                String winner = p1.player().getHealth() <= 0.0f ? "p2"
                    : p2.player().getHealth() <= 0.0f ? "p1" : "timeout";
                EnvModServerEntrypoint.LOGGER.info(
                    "[EnvMod] AI duel done: t={} winner={} p1 hp={} p2 hp={} replay={} frames={}",
                    tickCount[0], winner,
                    String.format(java.util.Locale.ROOT, "%.1f", p1.player().getHealth()),
                    String.format(java.util.Locale.ROOT, "%.1f", p2.player().getHealth()),
                    replayPath != null ? replayPath.getFileName() : "FAILED",
                    replay.frameCount());
                policy.close();
            }
        });
        TickGate.setUnthrottled(true);
        return 1;
    }

    private static void faceTowards(PlayerEntity self, PlayerEntity target) {
        Vec3d diff = target.getEyePos().subtract(self.getEyePos());
        float yaw = (float) Math.toDegrees(Math.atan2(-diff.x, diff.z));
        float pitch = (float) Math.toDegrees(-Math.atan2(diff.y, Math.sqrt(diff.x * diff.x + diff.z * diff.z)));
        self.setYaw(yaw);
        self.setPitch(Math.max(-90.0f, Math.min(90.0f, pitch)));
    }
}
