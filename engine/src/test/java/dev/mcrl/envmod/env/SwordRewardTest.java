package dev.mcrl.envmod.env;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

final class SwordRewardTest {
    @Test
    void terminalOutcomes() {
        assertEquals(1.0, SwordReward.terminal(3.0, 0.0, true), 1e-12);
        assertEquals(-1.0, SwordReward.terminal(0.0, 3.0, true), 1e-12);
        assertEquals(0.0, SwordReward.terminal(4.0, 5.0, true), 1e-12);
        assertEquals(0.0, SwordReward.terminal(0.0, 0.0, true), 1e-12);
    }

    @Test
    void timeoutPhiCollapsesToZero() {
        SwordReward.Components reward = SwordReward.step(
            12.0, 8.0, 12.0, 8.0, 0.0, 0.0, true, 1.0);
        assertEquals(-SwordReward.phi(12.0, 8.0), reward.pbrs(), 1e-12);
        assertEquals(0.0, reward.term(), 1e-12);
    }

    @Test
    void remainingTimeUsesSixHundredTickScale() {
        assertEquals(1.0, SwordReward.remainingTimeObs(0, 12000), 1e-12);
        assertEquals(0.5, SwordReward.remainingTimeObs(11700, 12000), 1e-12);
        assertEquals(0.0, SwordReward.remainingTimeObs(600, 600), 1e-12);
    }
}
