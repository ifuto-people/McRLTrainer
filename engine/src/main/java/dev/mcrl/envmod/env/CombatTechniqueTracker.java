package dev.mcrl.envmod.env;

import net.minecraft.entity.player.PlayerEntity;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Detects Sword PvP techniques from input patterns and combat events.
 * Technique list sourced from minecraft.wiki/w/Tutorial:PvP_(Java_Edition).
 * Each technique fires a one-time milestone for the dashboard.
 */
public final class CombatTechniqueTracker {

    private final TransitionWriter writer;
    private final Deque<long[]> forwardHistory = new ArrayDeque<>();
    private long lastAttackTick = -1;
    private long lastAttackLandedTick = -1;
    private long lastHitTakenTick = -1;
    private long lastCritTick = -1;
    private int comboCount = 0;
    private long combatTicks = 0;
    private long strafeTicks = 0;
    private boolean strafeMilestoneFired = false;
    private boolean sprintHitFired = false;

    public CombatTechniqueTracker(TransitionWriter writer) {
        this.writer = writer;
    }

    /** Called every tick. */
    public void onUpdate(long tick, PlayerEntity player,
                         float forward, float sideways,
                         boolean attacking, boolean attackLanded,
                         boolean tookDamage, boolean enemyTookDamage,
                         double distanceToEnemy) {
        boolean isForward = forward > 0.1f;
        boolean isSideways = Math.abs(sideways) > 0.1f;
        boolean isCrit = !player.isOnGround() && player.fallDistance > 0.0f;
        boolean sprinting = player.isSprinting();
        float cooldown = player.getAttackCooldownProgress(0.0f);

        // Record input history
        this.forwardHistory.addLast(new long[]{tick, isForward ? 1 : 0});
        if (this.forwardHistory.size() > 20) this.forwardHistory.removeFirst();

        if (attacking) this.lastAttackTick = tick;
        if (attackLanded) this.lastAttackLandedTick = tick;

        // ── W-tap ──
        if (attackLanded) {
            boolean sawRelease = false;
            for (long[] entry : this.forwardHistory) {
                long dt = tick - entry[0];
                if (dt > 0 && dt <= 5 && entry[1] == 0) { sawRelease = true; break; }
            }
            if (sawRelease) this.writer.milestone("wtap",
                "W-Tap！（スプリントリセット → ノックバック増加）");
        }

        // ── Crit + Crit-spam + Sprint-crit ──
        if (attackLanded && isCrit) {
            this.writer.milestone("crit", "クリティカルヒット！（1.5倍ダメージ）");
            if (this.lastCritTick > 0 && tick - this.lastCritTick <= 15)
                this.writer.milestone("critspam", "クリティカル連打！（Crit chain）");
            this.lastCritTick = tick;
            if (sprinting) this.writer.milestone("sprintcrit",
                "スプリントクリティカル！（Crit-chain 状態）");
        }

        // ── Sprint-hit ──
        if (attackLanded && sprinting && !this.sprintHitFired) {
            this.writer.milestone("sprinthit", "スプリントヒット！（ノックバック増加）");
            this.sprintHitFired = true;
        }

        // ── Half-swing ──
        if (attackLanded && cooldown >= 0.848f && cooldown < 0.999f)
            this.writer.milestone("halfswing", "ハーフスイング！（85-100% 高速攻撃）");

        // ── S-tap ──
        if (this.lastAttackLandedTick > 0 && tick - this.lastAttackLandedTick <= 3 && forward < -0.1f)
            this.writer.milestone("stap", "S-Tap！（ヒット後バックステップ）");

        // ── Hit-select ──
        if (this.lastHitTakenTick > 0 && tick - this.lastHitTakenTick <= 3 && attackLanded)
            this.writer.milestone("hitselect", "ヒットセレクト！（被KB中攻撃 KB減少40%）");

        // ── P-crit ──
        if (this.lastHitTakenTick > 0 && tick - this.lastHitTakenTick <= 8
            && attackLanded && isCrit)
            this.writer.milestone("pcrit", "P-Crit！（相手のKBを利用したクリティカル）");

        // ── No-KB crit ──
        if (attackLanded && isCrit && isForward)
            this.writer.milestone("nokbcrit", "No-KB Crit！（前進クリティカル 密着維持）");

        // ── Double crit ──
        if (attackLanded && isCrit && this.lastCritTick > 0
            && tick - this.lastCritTick <= 10 && tick != this.lastCritTick)
            this.writer.milestone("doublecrit", "ダブルクリティカル！（Crit→P-Crit 連続）");

        // ── Combo ──
        if (attackLanded && enemyTookDamage) {
            this.comboCount++;
            if (this.comboCount == 3) this.writer.milestone("combo3", "コンボ 3回！");
            if (this.comboCount == 5) this.writer.milestone("combo5", "コンボ 5回！！");
            if (this.comboCount >= 7) this.writer.milestone("combo7", "コンボ " + this.comboCount + "回！！！");
        }
        if (tookDamage) { this.comboCount = 0; this.lastHitTakenTick = tick; }

        // ── Strafe ──
        if (attacking || isSideways || (this.lastAttackLandedTick > 0 && tick - this.lastAttackLandedTick < 20)) {
            this.combatTicks++;
            if (isSideways) this.strafeTicks++;
            if (this.combatTicks >= 30 && !this.strafeMilestoneFired
                && (float) this.strafeTicks / this.combatTicks > 0.3f) {
                this.writer.milestone("strafe", "ストレイフィング！（左右移動で攻撃回避）");
                this.strafeMilestoneFired = true;
            }
        }

        // ── Outspacing ──
        if (attackLanded && distanceToEnemy >= 2.5 && distanceToEnemy <= 3.0)
            this.writer.milestone("outspacing", "アウトスペーシング！（リーチ端攻撃）");
    }
}
