package dev.mcrl.envmod.kit;

import dev.mcrl.envmod.env.CrosshairPick;
import dev.mcrl.envmod.human.MotorLayer;
import dev.mcrl.envmod.infer.OnnxPolicy;
import dev.mcrl.envmod.player.VirtualPlayer;
import net.minecraft.entity.Entity;

/**
 * Applies one policy step as vanilla player input.
 * Head indices follow the spec: move_x {none, A, D}, move_z {none, W, S}, jump/lmb {0, 1}.
 */
public final class CombatActions {

    private CombatActions() {
    }

    public static int moveX(int[] actions) {
        int index = actions.length > 0 ? actions[0] : 0;
        return index == 1 ? -1 : index == 2 ? 1 : 0;
    }

    public static int moveZ(int[] actions) {
        int index = actions.length > 1 ? actions[1] : 0;
        return index == 1 ? 1 : index == 2 ? -1 : 0;
    }

    public static boolean apply(VirtualPlayer self, VirtualPlayer target, OnnxPolicy.PolicyOutput output,
                                MotorLayer motor, long tick) {
        int[] actions = output.categoricalActions();
        int moveX = moveX(actions);
        int moveZ = moveZ(actions);
        boolean jump = actions.length > 2 && actions[2] == 1;
        boolean lmb = actions.length > 3 && actions[3] == 1;
        motor.applyMouse(self.player(), output.deltaYaw() * 30.0, output.deltaPitch() * 17.5);
        float sideways = moveX > 0 ? 1.0f : moveX < 0 ? -1.0f : 0.0f;
        float forward = moveZ > 0 ? 1.0f : moveZ < 0 ? -1.0f : 0.0f;
        self.input(sideways, forward, jump, false);
        self.player().setSprinting(self.noteForward(forward));
        self.commitPose();
        if (!lmb || !motor.canClick(tick)) {
            return false;
        }
        motor.onClick(tick);
        Entity hit = CrosshairPick.targetedEntity(self.player());
        boolean hitOpponent = hit == target.player();
        if (hit != null) {
            self.attack(hit, self.player().isSneaking());
        }
        self.swing();
        return hitOpponent;
    }
}
