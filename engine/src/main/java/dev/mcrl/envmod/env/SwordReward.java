package dev.mcrl.envmod.env;

/**
 * Sword reward from the 2026-12-27 spec:
 * terminal win/loss/draw + HP-difference PBRS + annealed explore damage.
 */
public final class SwordReward {
    public static final double H = 20.0;
    public static final double C_PHI = 0.5;
    public static final double C_DMG = 0.5;
    public static final double W_TAKEN = 0.8;
    public static final double GAMMA = 0.997;

    private SwordReward() {
    }

    public record Components(double total, double term, double pbrs, double explore) {
    }

    public static double clamp(double value, double lo, double hi) {
        return Math.max(lo, Math.min(hi, value));
    }

    public static double phi(double hSelf, double hOpp) {
        return C_PHI * (clamp(hSelf, 0.0, H) - clamp(hOpp, 0.0, H)) / H;
    }

    public static double remainingTimeObs(long elapsedTicks, long limitTicks) {
        return clamp((limitTicks - elapsedTicks) / 600.0, 0.0, 1.0);
    }

    public static double terminal(double hSelf2, double hOpp2, boolean done) {
        if (!done) {
            return 0.0;
        }
        boolean meDead = hSelf2 <= 0.0;
        boolean oppDead = hOpp2 <= 0.0;
        if (oppDead && !meDead) {
            return 1.0;
        }
        if (meDead && !oppDead) {
            return -1.0;
        }
        return 0.0;
    }

    public static Components step(
            double hSelf, double hOpp, double hSelf2, double hOpp2,
            double dealt, double taken, boolean done, double alpha) {
        double term = terminal(hSelf2, hOpp2, done);
        double phi2 = done ? 0.0 : phi(hSelf2, hOpp2);
        double pbrs = GAMMA * phi2 - phi(hSelf, hOpp);
        double explore = alpha * C_DMG * (dealt - W_TAKEN * taken) / H;
        return new Components(term + pbrs + explore, term, pbrs, explore);
    }
}
