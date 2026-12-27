package dev.mcrl.envmod.env;

/**
 * Lightweight fight analysis. Remembers the last stretch, predicts the next
 * opponent motion, and scores whether that prediction was right. Does not choose actions.
 */
final class FightAnalysis {
    static final int BASE = 146;
    private static final int WINDOW = 16;
    private static final int HORIZON = 6;
    private final float[] lateral = new float[WINDOW];
    private final float[] closing = new float[WINDOW];
    private final float[] distance = new float[WINDOW];
    private final float[] airborne = new float[WINDOW];
    private final float[] sprint = new float[WINDOW];
    private int count;
    private int cursor;
    private float previousDistance = Float.NaN;
    private float previousSelfHp = Float.NaN;
    private float previousEnemyHp = Float.NaN;
    private int unseen;
    private int combo;
    private int taken;
    private int sinceExchange = 40;
    private float selfDrop;
    private float enemyDrop;
    private boolean hasPrediction;
    private float predictedLateral;
    private float predictedClosing;
    private float predictedDistance;
    private float horizonDistance;
    private float lateralError;
    private float closingError;
    private float distanceError;
    private float accuracy = 0.5f;
    private float surprise;

    void reset() {
        this.count = 0;
        this.cursor = 0;
        this.previousDistance = Float.NaN;
        this.previousSelfHp = Float.NaN;
        this.previousEnemyHp = Float.NaN;
        this.unseen = 0;
        this.combo = 0;
        this.taken = 0;
        this.sinceExchange = 40;
        this.selfDrop = 0.0f;
        this.enemyDrop = 0.0f;
        this.hasPrediction = false;
        this.predictedLateral = 0.0f;
        this.predictedClosing = 0.0f;
        this.predictedDistance = 0.0f;
        this.horizonDistance = 0.0f;
        this.lateralError = 0.0f;
        this.closingError = 0.0f;
        this.distanceError = 0.0f;
        this.accuracy = 0.5f;
        this.surprise = 0.0f;
    }

    void apply(float[] obs) {
        float selfHp = obs[0];
        if (!Float.isNaN(this.previousSelfHp) && selfHp < this.previousSelfHp - 0.01f) {
            this.taken++;
            this.selfDrop += this.previousSelfHp - selfHp;
            this.sinceExchange = 0;
        }
        this.previousSelfHp = selfHp;

        if (obs[128] > 0.5f) {
            this.unseen = 0;
            float dist = obs[135];
            float side = lateralOf(obs);
            float close = Float.isNaN(this.previousDistance) ? 0.0f : this.previousDistance - dist;
            score(side, close, dist);
            this.previousDistance = dist;
            push(side, close, dist, obs[136] < 0.5f ? 1.0f : 0.0f, obs[137]);
            float enemyHp = obs[139];
            if (enemyHp > 0.0f) {
                if (!Float.isNaN(this.previousEnemyHp) && enemyHp < this.previousEnemyHp - 0.01f) {
                    this.combo++;
                    this.enemyDrop += this.previousEnemyHp - enemyHp;
                    this.sinceExchange = 0;
                }
                this.previousEnemyHp = enemyHp;
            }
            predict(dist);
        } else {
            this.unseen++;
            this.previousDistance = Float.NaN;
            this.hasPrediction = false;
        }
        this.sinceExchange++;
        write(obs);
    }

    private void score(float side, float close, float dist) {
        if (!this.hasPrediction) {
            return;
        }
        float latMiss = Math.abs(this.predictedLateral - side);
        float closeMiss = Math.abs(this.predictedClosing - close);
        float distMiss = Math.abs(this.predictedDistance - dist);
        this.lateralError = ema(this.lateralError, latMiss);
        this.closingError = ema(this.closingError, closeMiss);
        this.distanceError = ema(this.distanceError, distMiss);
        this.surprise = latMiss;
        this.accuracy = 1.0f / (1.0f + this.lateralError + this.closingError + this.distanceError / 4.0f);
    }

    private void predict(float dist) {
        float side = mean(this.lateral);
        float close = mean(this.closing);
        this.predictedLateral = side + 0.4f * trend(this.lateral);
        this.predictedClosing = close + 0.4f * trend(this.closing);
        this.predictedDistance = dist - this.predictedClosing;
        this.horizonDistance = dist - this.predictedClosing * HORIZON;
        this.hasPrediction = true;
    }

    private static float lateralOf(float[] obs) {
        float dx = obs[129];
        float dz = obs[131];
        float horiz = (float) Math.sqrt(dx * dx + dz * dz);
        if (horiz <= 1.0e-4f) {
            return 0.0f;
        }
        return obs[132] * (-dz / horiz) + obs[134] * (dx / horiz);
    }

    private void push(float side, float close, float dist, float air, float sprinting) {
        this.lateral[this.cursor] = side;
        this.closing[this.cursor] = close;
        this.distance[this.cursor] = dist;
        this.airborne[this.cursor] = air;
        this.sprint[this.cursor] = sprinting;
        this.cursor = (this.cursor + 1) % WINDOW;
        if (this.count < WINDOW) {
            this.count++;
        }
    }

    private void write(float[] obs) {
        if (this.count == 0) {
            return;
        }
        float fill = Math.min(1.0f, this.count / (float) WINDOW);
        float visible = Math.max(0.0f, 1.0f - this.unseen / 30.0f);
        float now = this.distance[(this.cursor + WINDOW - 1) % WINDOW];
        int ago = Math.min(this.count, WINDOW);
        float old = this.distance[(this.cursor + WINDOW - ago) % WINDOW];
        obs[BASE] = fill * visible * this.accuracy;
        obs[BASE + 1] = mean(this.lateral);
        obs[BASE + 2] = mean(this.closing);
        obs[BASE + 3] = (now - old) / 4.0f;
        obs[BASE + 4] = this.predictedLateral;
        obs[BASE + 5] = this.predictedClosing;
        obs[BASE + 6] = this.horizonDistance / 8.0f;
        obs[BASE + 7] = this.lateralError;
        obs[BASE + 8] = this.closingError;
        obs[BASE + 9] = this.distanceError / 4.0f;
        obs[BASE + 10] = this.accuracy;
        obs[BASE + 11] = clamp((this.enemyDrop - this.selfDrop) / 8.0f);
        obs[BASE + 12] = Math.min(1.0f, this.combo / 6.0f);
        obs[BASE + 13] = Math.min(1.0f, this.taken / 6.0f);
        obs[BASE + 14] = this.surprise;
        obs[BASE + 15] = mean(this.sprint);
        obs[BASE + 16] = mean(this.airborne);
        obs[BASE + 17] = Math.min(1.0f, this.sinceExchange / 40.0f);
    }

    private float trend(float[] values) {
        if (this.count < 4) {
            return 0.0f;
        }
        float latest = values[(this.cursor + WINDOW - 1) % WINDOW];
        float earlier = values[(this.cursor + WINDOW - 4) % WINDOW];
        return latest - earlier;
    }

    private float mean(float[] values) {
        float sum = 0.0f;
        for (int i = 0; i < this.count; i++) {
            sum += values[i];
        }
        return sum / this.count;
    }

    private static float ema(float previous, float sample) {
        return previous == 0.0f ? sample : previous * 0.8f + sample * 0.2f;
    }

    private static float clamp(float value) {
        return Math.max(-1.0f, Math.min(1.0f, value));
    }
}
