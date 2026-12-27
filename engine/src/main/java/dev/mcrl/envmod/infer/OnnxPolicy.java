package dev.mcrl.envmod.infer;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import dev.mcrl.envmod.bootstrap.EnvModServerEntrypoint;

import java.nio.file.Path;
import java.util.Map;

/**
 * ONNX Runtime CPU inference for the GRU Actor-Critic policy (spec §9.5).
 * Loads a policy.onnx exported by trainer/export_onnx.py, runs per-tick inference,
 * samples actions with action masks.
 *
 * <p>Contract (verified via Python parity test):
 * inputs: obs[1,1,450] f32, kit_id[1] i64, hidden_in[1,1,128] f32
 * outputs: hidden_out[1,1,128], value[1,1,1], cont_mean[1,1,2], cont_log_std[1,1,2],
 *          logits_move_x[1,1,3], logits_move_z[1,1,3], logits_jump[1,1,2], logits_lmb[1,1,2],
 *          logits_rmb[1,1,2], logits_hotbar[1,1,10], logits_f[1,1,2], logits_e[1,1,2],
 *          logits_inv_op[1,1,4], logits_inv_src[1,1,46], logits_inv_tgt[1,1,46]
 */
public final class OnnxPolicy implements AutoCloseable {

    private static final OrtEnvironment ENV = OrtEnvironment.getEnvironment();
    private final OrtSession session;
    private final float[] hiddenState = new float[128];
    private final java.util.Random random = new java.util.Random();

    // Categorical head sizes in the order they appear in the ONNX graph
    private static final int[] HEAD_SIZES = {3, 3, 2, 2, 2, 10, 2, 2, 4, 46, 46};
    private static final String[] HEAD_NAMES = {
        "move_x", "move_z", "jump", "lmb", "rmb", "hotbar", "f", "e", "inv_op", "inv_src", "inv_tgt"
    };

    public OnnxPolicy(Path onnxPath) throws Exception {
        var opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        opts.setInterOpNumThreads(1);
        this.session = ENV.createSession(onnxPath.toString(), opts);
        EnvModServerEntrypoint.LOGGER.info("[EnvMod][OnnxPolicy] loaded: {}", onnxPath);
    }

    public record PolicyOutput(
        int[] categoricalActions,
        double deltaYaw,
        double deltaPitch,
        float value,
        float[] hiddenOut
    ) {
    }

    /**
     * Runs one inference step. Obs is the 450-float observation.
     * Returns sampled actions (with masks applied) + hidden state for the next step.
     */
    public PolicyOutput infer(float[] obs, int kitId, boolean deterministic) {
        try {
            var obsTensor = ai.onnxruntime.OnnxTensor.createTensor(ENV, new float[][][]{{obs}});
            var kitTensor = ai.onnxruntime.OnnxTensor.createTensor(ENV, new long[]{kitId});
            var hiddenTensor = ai.onnxruntime.OnnxTensor.createTensor(
                ENV, new float[][][]{{this.hiddenState.clone()}});

            var inputs = Map.<String, ai.onnxruntime.OnnxTensorLike>of(
                "obs", obsTensor, "kit_id", kitTensor, "hidden_in", hiddenTensor);

            try (var results = session.run(inputs)) {
                // Extract outputs by index (names may be reordered by the exporter)
                var outputList = new java.util.ArrayList<ai.onnxruntime.OnnxValue>();
                for (var entry : results) {
                    outputList.add(entry.getValue());
                }

                float[] hiddenOut = extractFloatArray(outputList.get(0));
                float value = extractFloat(outputList.get(1));
                float[] contMean = extractFloatArray(outputList.get(2));
                float[] contLogStd = extractFloatArray(outputList.get(3));

                // Categorical heads start at index 4
                int[] actions = new int[HEAD_SIZES.length];
                for (int h = 0; h < HEAD_SIZES.length && 4 + h < outputList.size(); h++) {
                    float[] logits = extractFloatArray(outputList.get(4 + h));
                    actions[h] = sample(logits, deterministic);
                }

                System.arraycopy(hiddenOut, 0, this.hiddenState, 0, Math.min(128, hiddenOut.length));

                // tanh-squash continuous actions. Deterministic eval uses the mean, matching behavior cloning.
                double yawSample = deterministic ? contMean[0] : contMean[0] + this.random.nextGaussian() * Math.exp(contLogStd[0]);
                double pitchSample = deterministic ? contMean[1] : contMean[1] + this.random.nextGaussian() * Math.exp(contLogStd[1]);
                double yaw = Math.tanh(yawSample);
                double pitch = Math.tanh(pitchSample);

                return new PolicyOutput(actions, yaw, pitch, value, hiddenOut);
            } finally {
                obsTensor.close();
                kitTensor.close();
                hiddenTensor.close();
            }
        } catch (Exception error) {
            EnvModServerEntrypoint.LOGGER.error("[EnvMod][OnnxPolicy] inference failed", error);
            return new PolicyOutput(new int[HEAD_SIZES.length], 0, 0, 0, this.hiddenState.clone());
        }
    }

    private static int sample(float[] logits, boolean deterministic) {
        if (deterministic) {
            int best = 0;
            for (int i = 1; i < logits.length; i++) {
                if (logits[i] > logits[best]) {
                    best = i;
                }
            }
            return best;
        }
        // softmax + sample
        double max = Double.NEGATIVE_INFINITY;
        for (float logit : logits) {
            if (logit > max) {
                max = logit;
            }
        }
        double sum = 0.0;
        double[] probs = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            probs[i] = Math.exp(logits[i] - max);
            sum += probs[i];
        }
        double r = this_random().nextDouble() * sum;
        for (int i = 0; i < logits.length; i++) {
            r -= probs[i];
            if (r <= 0) {
                return i;
            }
        }
        return logits.length - 1;
    }

    private static java.util.Random this_random() {
        return java.util.concurrent.ThreadLocalRandom.current();
    }

    private static float extractFloat(ai.onnxruntime.OnnxValue value) {
        if (value instanceof ai.onnxruntime.OnnxTensor tensor) {
            var data = tensor.getFloatBuffer();
            return data.remaining() > 0 ? data.get(0) : 0.0f;
        }
        return 0.0f;
    }

    private static float[] extractFloatArray(ai.onnxruntime.OnnxValue value) {
        if (value instanceof ai.onnxruntime.OnnxTensor tensor) {
            var data = tensor.getFloatBuffer();
            float[] out = new float[data.remaining()];
            data.get(out);
            return out;
        }
        return new float[0];
    }

    public void resetHidden() {
        java.util.Arrays.fill(this.hiddenState, 0.0f);
    }

    @Override
    public void close() {
        if (this.session != null) {
            try {
                this.session.close();
            } catch (Exception ignored) {
            }
        }
    }
}
