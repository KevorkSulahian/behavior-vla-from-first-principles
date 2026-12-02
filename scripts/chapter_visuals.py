"""Generate compact, self-contained diagrams for the chapter worked examples."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from behavior_course.viz import INK, SERIES

# Each entry is grounded in the corresponding chapter's worked example or workflow.
# The third column records the conclusion a reader should be able to derive from the diagram.
DIAGRAMS = {
    "00": ("Trace a claim to its evidence", (
        ("Published statement", "Write one testable claim.\nRecord the source location."),
        ("Released code", "Pin the repository, commit\nand exact symbol."),
        ("Observed result", "Test the behavior and record\nthe environment.")),
        "A commit fixes a code tree. A run manifest connects that tree to an experiment."),
    "01": ("One R1Pro command, three meanings", (
        ("Base · index 0", "0.20 m/s\nVelocity command"),
        ("Left arm · index 7", "0.55 − 0.40 = 0.15 rad\nJoint target relative to state"),
        ("Left gripper · index 14", "+1.0\nNormalized opening target")),
        "All three entries fit in the same vector. The controller interprets them in different units."),
    "02": ("Locate a camera point in robot coordinates", (
        ("Camera coordinates", "(2, 0) m\nTwo metres along camera x"),
        ("Rotate the axes", "(0, 2) m\nCamera x points along robot y"),
        ("Add camera origin", "(1, 0) + (0, 2) m\nRobot point = (1, 2) m")),
        "An independent landmark test detects a reversed transform even if a round trip passes."),
    "08": ("Remove a key before normalizing attention", (
        ("Unmasked masses", "[1, 2, 1]\nNormalize to [¼, ½, ¼]"),
        ("Hide the middle key", "[1, 0, 1]\nNormalize to [½, 0, ½]"),
        ("Retrieve values", "Values [0, 3, 8]\nOutput shifts from 3.5 to 4")),
        "Removing a key redistributes its mass across the visible keys."),
    "09": ("Follow a token through the action expert", (
        ("Observation prefix", "Image and language tokens\ncontribute keys and values."),
        ("Noisy action suffix", "Action and flow time condition\nthe expert’s query."),
        ("Velocity output", "Retrieval informs the expert’s\nupdate in action space.")),
        "The expert can predict a different velocity for the same noisy action when the observation changes."),
    "11": ("Where FAST trades precision for a shorter sequence", (
        ("Transform", "DCT along time concentrates\nsmooth signals in low frequencies."),
        ("Quantize", "Round coefficients to integers.\nSome detail is lost here."),
        ("Merge symbols", "BPE combines common sequences.\nDecoding restores the integers.")),
        "Token merging preserves the quantized coefficients. Reconstruction error comes from quantization."),
    "12": ("Four tensor slots, two valid targets", (
        ("Episode tail", "Last two commands are 4 and 5.\nThe episode ends next."),
        ("Fixed-size window", "[4, 5, 0, 0]\nValid = [1, 1, 0, 0]"),
        ("Normalize", "[0.5, 1, −1.5, −1.5]\nLoss uses only the valid slots.")),
        "Padding belongs to the representation. The validity mask determines which entries supervise the policy."),
    "13": ("An identical observation can require opposite actions", (
        ("Task 0", "Observation = 2\nSelect row +1 → action +2"),
        ("Task 1", "Observation = 2\nSelect row −1 → action −2"),
        ("Task ID omitted", "Best constant prediction = 0\nMean squared error = 4")),
        "In this balanced toy example the observation is ambiguous. The task lookup resolves it."),
    "14": ("Three observations trigger one stage move", (
        ("Tick 0", "Prediction 2\nHistory [2] · stage 0"),
        ("Tick 1", "Prediction 2\nHistory [2, 2] · stage 0"),
        ("Tick 2", "Prediction 2\nAdvance to 1 and clear history.")),
        "The implemented skip rule advances a single stage after three matching votes two stages ahead."),
    "15": ("One blocked edge can still leave a two-layer path", (
        ("Layer 0", "A protected token contains\nthe label."),
        ("Layer 1", "An intermediate token can read\nthe protected token."),
        ("Layer 2", "The output reads the intermediate.\nTwo hops transmit the label.")),
        "Check reachability across layers. Blocking the direct protected-token → output edge is one check."),
    "16": ("Follow a gripper override across the threshold", (
        ("Width −0.95", "The closure test is false.\nThe proposed command remains."),
        ("Width −0.99", "The closure test is true.\nThe task and stage forbid closure."),
        ("Override", "Replace the pending chunk.\nSet the offending gripper to +1.")),
        "This logic reacts to width and task state. Width alone cannot establish whether a grasp succeeded."),
    "18": ("Read layer mixing by destination row", (
        ("Source layer values", "[10, 20, 30]\nThree scalar layer signatures"),
        ("Change row 0", "Replace [1, 0, 0] with [0, 0, 1].\nDestination 0 now reads source 2."),
        ("Check both axes", "Correct result [30, 20, 30]\nTranspose gives [0, 20, 40].")),
        "An asymmetric mix reveals a transposition that identity initialization cannot detect."),
    "20": ("Read gradients at the shared trunk and both heads", (
        ("Action loss", "Trunk gradient −2\nAction head −2 · auxiliary head 0"),
        ("Auxiliary loss", "Trunk gradient +4\nAction head 0 · auxiliary head +4"),
        ("Auxiliary weight 0.05", "Trunk −1.8\nAction head −2 · auxiliary head +0.2")),
        "The two losses push the trunk in opposite directions at this parameter setting."),
    "21": ("A chunk boundary compares commands at actual execution ticks", (
        ("Observe at tick 0", "Old chunk [0, 1, 2, 3]\nStart computing the replacement."),
        ("Two ticks elapse", "Old commands 0 and 1 execute.\nThe replacement arrives at tick 2."),
        ("Switch chunks", "Replacement starts at 1.\nBoundary jump is zero.")),
        "Here zero jump repeats the previous command. Check time alignment and progress as well as smoothness."),
    "23": ("A short event can be lost during resampling", (
        ("Predict", "The chunk has a smooth arm ramp\nand a brief gripper pulse."),
        ("Compare range", "Check the gripper’s full range\nbefore resampling."),
        ("Choose execution", "Keep the uncompressed timing\nwhen the guard detects variation.")),
        "A smooth joint trajectory and an abrupt gripper transition have different timing requirements."),
    "24": ("Three checkpoints in a checkpoint smoke test", (
        ("Release identity", "Read the revision and task-to-\ncheckpoint assignment."),
        ("Load contract", "Check the config, parameter\nmetadata and action shape."),
        ("Dummy inference", "Read the measured output.\nThe controller receives 23 values.")),
        "A passing smoke record establishes execution of the interface. Task outcomes require a closed-loop trial."),
    "25": ("A camera fault can precede the first policy call", (
        ("Scene loads", "The initial image can show\nusable room geometry."),
        ("Zero-action control", "Compare consecutive images\nwith the camera diagnostic."),
        ("Investigate render", "Geometry drops out even without\nlearned policy commands.")),
        "A clean reset frame is one observation. Inspect continuity before accepting the run for evaluation."),
    "27": ("Keep the rollout’s clocks separate", (
        ("Video frames", "Radio: the first flagged frame\nis frame 0."),
        ("Policy wrapper steps", "First logged stage advance\nis at wrapper step 60."),
        ("Evaluator termination", "The result records total steps\nand final q-score.")),
        "The records order events at episode scale. A per-frame causal claim needs synchronized timestamps."),
    "28": ("Compare the first observable faults", (
        ("Radio · instance 242", "First flagged video frame 0\nFirst stage advance · step 60"),
        ("Popcorn · instance 59", "First flagged video frame 1\nFirst stage advance · step 2220"),
        ("Terminal scores", "Both final q-scores are 0.\nGoal changes lack frame timing.")),
        "Video frame and wrapper step are distinct indices. The figures establish corruption and incomplete goals."),
    "30": ("Audit a baseline interface before comparing scores", (
        ("Observations", "Match cameras, state fields\nand task conditioning."),
        ("Commands", "Match robot, units, absolute vs.\ndelta targets and control rate."),
        ("Protocol", "Use the same task instances,\ntermination and scoring.")),
        "Resizing an image is testable. Missing control semantics require an explicit adapter and validation."),
    "32": ("Match the failure label to the observable", (
        ("Missing room geometry", "Video shows a visual dropout.\nLabel observation corruption."),
        ("Crash during loading", "The smoke log ends before control.\nLabel simulator startup failure."),
        ("Zero q and stage reversals", "Physical failure is ambiguous.\nRequest wrist video and width.")),
        "Evidence can establish the first symptom while leaving the underlying cause uncertain."),
    "34": ("Distinguish an available field from an accessed field", (
        ("Observation arrives", "Both base velocity and global\npose are present."),
        ("Instrument reads", "Log dictionary accesses through\nthe policy’s preprocessing path."),
        ("Audit", "Flag a read of global pose.\nKeep evaluator inputs separate.")),
        "A field inventory is only the starting point. Inspect both static references and executed read paths."),
    "35": ("Make each capstone claim auditable", (
        ("Claim", "A recorded zero-action run\nshows repeated dropouts."),
        ("Recompute", "286 flagged frames / 600 total\n≈ 47.7% by the saved threshold."),
        ("Scope", "One run and one threshold.\nRecord the missing control.")),
        "Use the same claim, evidence, calculation and limitation structure for all four submission rows."),
    "36": ("What unlocks a live extension?", (
        ("Inference evidence", "Identify a released checkpoint\nand its recorded smoke result."),
        ("Closed-loop evidence", "Require renderer-valid results\nand a matched comparison."),
        ("Design review", "Inspect the audit and gate table.\nDraft an experiment card.")),
        "The live work stays gated. The CPU design illustration in Chapter 40 remains available."),
    "37": ("Choose a model under an evaluation budget", (
        ("Match the interface", "State which camera, action and\nconditioning contracts you support."),
        ("Match the budget", "Fix the task suite and trials.\nRecord compute and seeds."),
        ("Compare eligible runs", "Use matched run records.\nTreat a smoke pass as readiness.")),
        "A pipeline smoke test can justify running an evaluation. Ranking requires comparable evaluation data."),
    "38": ("Change one mechanism in a training comparison", (
        ("Fix the batch", "Reuse the clean chunks, noise\ndraws and initial parameters."),
        ("Change the covariance", "Multiply the same draws by\na different Cholesky factor."),
        ("Measure the update", "Both interpolated inputs and\nvelocity targets change.")),
        "One update checks the training path. Replicated held-out scores are needed to rank the policies."),
    "39": ("Which parameters receive a gradient?", (
        ("Shared batch", "Keep examples and initial\nweights fixed."),
        ("Action loss", "Pass through the trunk and head.\nBoth receive gradients."),
        ("Representation loss", "Read the trunk output directly.\nThe unused head has no gradient.")),
        "Check trainable parameters and actual gradient destinations separately."),
    "40": ("Predict a representation and check for collapse", (
        ("Context and action", "Encode the current observation.\nCondition on the command."),
        ("Target representation", "Encode the future observation.\nCompare in representation space."),
        ("Evaluate", "Hold out episodes. Compare with\npersistence and shuffled actions.")),
        "A constant representation can give low loss. Check target spread and action sensitivity."),
}

CHARTS = {
    "03": ("Low demonstration error can hide rollout drift", "SYNTHETIC", "The toy learner keeps the 0.4 sideways offset while the expert corrects toward the path."),
    "04": ("A transpose can pass the shape check", "SYNTHETIC", "The output for input (2, 3) changes from (7, 10) to (1, 14) when you transpose the weights."),
    "05": ("Shuffling pairs can erase covariance", "SYNTHETIC", "The re-pairing preserves both sample variances and changes the covariance from 13.33 to 0."),
    "07": ("A correct gradient can still give a bad update", "SYNTHETIC", "Starting at weight 1, a step of 0.125 reaches the minimum. A step of 0.30 overshoots and increases loss."),
    "17": ("Matching marginal spread leaves different joint structure", "SYNTHETIC", "The same base draws produce a tilted cloud after the correlation transform. Both target marginal variances are one."),
    "19": ("Averaging draws reduces only within-example noise", "SYNTHETIC", "With between-example variance 1 and within-example variance 4, the total variance approaches a floor of 1."),
    "22": ("A pinned prefix moves its neighbor through correlation", "SYNTHETIC", "Fixing the prefix to 0.3 moves the free coordinate down, leaves it unchanged, or moves it up as correlation crosses zero."),
    "29": ("LIBERO success estimates have finite-trial uncertainty", "REAL", "Wilson intervals are computed from the saved ten-trial-per-task runs. They describe those trials, with a separate estimate for each suite."),
    "31": ("Partial credit and success answer different questions", "SYNTHETIC", "The partial episode earns one third on the q-score and zero on binary success. The completed episode earns one on both."),
    "33": ("Compare the same seed across noise conditions", "SYNTHETIC", "Each line joins the reported MSE for one matched training seed. The effect belongs to this toy experiment."),
}


def padded_window():
    fig, ax = plt.subplots(figsize=(8.7, 2.75), layout="tight")
    ax.set_title("Four tensor slots, two valid targets", loc="left", weight="bold")
    ax.set(xlim=(-2.5, 4), ylim=(-0.35, 3.25))
    ax.axis("off")
    rows = (
        ("Raw command", ["4", "5", "0", "0"]),
        ("Normalized", ["0.5", "1", "−1.5", "−1.5"]),
        ("Loss mask", ["1", "1", "0", "0"]),
    )
    for col in range(4):
        ax.text(col + 0.42, 2.88, f"Step {col}", ha="center")
    for i, (label, values) in enumerate(rows):
        y = 2.39 - i
        ax.text(-2.43, y, label, va="center", weight="bold")
        for col, value in enumerate(values):
            valid = col < 2
            color = SERIES[0] if valid else INK["muted"]
            ax.add_patch(plt.Rectangle((col, y-0.32), 0.84, 0.64, fc=color, alpha=0.15, ec="none"))
            ax.text(col + 0.42, y, value, ha="center", va="center", size=13)
    ax.text(2.95, -0.18, "Padding · ignored by loss", ha="center", color=INK["secondary"], fontsize=9)
    return fig


def kv_axes():
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.15), layout="tight")
    fig.suptitle("An asymmetric mix exposes a swapped axis", weight="bold")
    mix = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 1]])
    cache = np.array([10, 20, 30])
    for panel, matrix, title in zip(axes, (mix, mix.T), ("Destination rows", "Transposed"), strict=True):
        panel.grid(False)
        panel.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        for row, col in np.ndindex(matrix.shape):
            value = matrix[row, col]
            panel.text(col, row, str(value), ha="center", va="center", color="white" if value else "#182539")
        panel.set(title=f"{title} → {list(map(int, matrix @ cache))}",
                  xticks=range(3), yticks=range(3), xlabel="Source layer", ylabel="Destination layer")
    return fig


def diagram(module):
    if module == "12":
        return padded_window()
    if module == "18":
        return kv_axes()
    title, stages, takeaway = DIAGRAMS[module]
    fig, ax = plt.subplots(figsize=(9.6, 2.7))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)
    ax.axis("off")
    ax.text(0.04, 0.91, title, size=17, weight="bold", color=INK["primary"], transform=ax.transAxes)
    for i, (heading, body) in enumerate(stages):
        x = 0.04 + i * 0.32
        ax.add_patch(plt.Rectangle((x, 0.28), 0.28, 0.50, fc=INK["surface"], ec=INK["grid"], transform=ax.transAxes))
        ax.plot([x, x + 0.28], [0.78, 0.78], color=SERIES[i], lw=3, transform=ax.transAxes)
        ax.text(x + 0.016, 0.69, heading, size=11.0, weight="bold", color=INK["primary"], transform=ax.transAxes)
        ax.text(x + 0.016, 0.57, body, size=9.1, va="top", linespacing=1.5, color=INK["secondary"], transform=ax.transAxes)
    if module in {"00", "02", "09", "11", "12", "14", "15", "16", "21", "23", "24", "25", "27", "34", "35", "36", "38", "40"}:
        for x in (0.32, 0.64):
            ax.annotate("", (x + 0.034, 0.52), (x + 0.005, 0.52), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->", "color": INK["secondary"], "lw": 1.3})
    ax.text(0.04, 0.13, takeaway, size=10.5, color=INK["secondary"], transform=ax.transAxes)
    return fig


def chart(module):
    fig, ax = plt.subplots(figsize=(8.7, 3.7), layout="tight")
    title, _, _ = CHARTS[module]
    fig.suptitle(title, weight="bold")
    if module == "03":
        from behavior_course.robotics import imitation

        states, actions = imitation.collect_demos(30, np.random.default_rng(6))
        learner = imitation.LinearBCPolicy.fit(states, actions)
        for policy, label, color in [(learner, "Behavior cloning", SERIES[1]),
                                     (imitation.expert_action, "Expert", SERIES[0])]:
            path = imitation.rollout(policy, [-0.8, 0.4])
            ax.plot(path[:, 1], label=label, color=color, lw=2.4)
        ax.set(xlabel="Rollout step after displaced reset", ylabel="Signed sideways offset", ylim=(-0.03, 0.47))
        ax.legend()
    elif module == "04":
        weights = np.array([[2, -1], [1, 4]])
        features = np.array([2, 3])
        display_pairs(ax, features @ weights, features @ weights.T, ["Action 0", "Action 1"],
                      ("Expected axis order", "Transposed weights"))
        ax.set_ylabel("Predicted action value")
    elif module == "05":
        paired = np.array([[-3., -6.], [-1., -2.], [1., 2.], [3., 6.]])
        shuffled = np.column_stack((paired[:, 0], paired[[1, 3, 0, 2], 1]))
        display_pairs(ax, np.cov(paired.T)[[0, 1, 0], [0, 1, 1]],
                      np.cov(shuffled.T)[[0, 1, 0], [0, 1, 1]],
                      ["Step 0 variance", "Step 1 variance", "Cross-covariance"], ("Paired", "Shuffled"))
        ax.set_ylabel("Sample covariance entry")
    elif module == "07":
        w = np.linspace(0.6, 6.1, 150)
        ax.plot(w, (2*w - 6)**2, color=SERIES[0], lw=2)
        for weight, label, offset in ((1., "Start", (-18, 10)), (3., "Step size 0.125", (-38, 14)),
                                       (5.8, "Step size 0.30", (-50, -24))):
            loss = (2*weight - 6)**2
            ax.scatter(weight, loss, color=SERIES[1], zorder=3)
            ax.annotate(label, (weight, loss), xytext=offset, textcoords="offset points")
        ax.set(xlabel="Weight", ylabel="Squared action error")
    elif module == "17":
        base = np.random.default_rng(17).normal(size=(600, 2))
        chunks = np.array([[0., 0.], [1., 1.2], [2., 2.1], [3., 2.8]])
        target = 0.5 * np.corrcoef(chunks.T) + 0.5 * np.eye(2)
        fig.clear()
        for i, (samples, name) in enumerate(((base, "Independent"), (base @ np.linalg.cholesky(target).T, "Correlated"))):
            panel = fig.add_subplot(1, 2, i + 1)
            panel.scatter(*samples.T, s=8, color=SERIES[i], alpha=0.45, linewidths=0)
            panel.set(xlim=(-3.8, 3.8), ylim=(-3.8, 3.8), aspect="equal",
                      title=f"{name} · empirical r = {np.corrcoef(samples.T)[0, 1]:.2f}",
                      xlabel="Action noise at step 0")
            if i == 0:
                panel.set_ylabel("Action noise at step 1")
        fig.suptitle(title, weight="bold")
    elif module == "19":
        draws = np.arange(1, 33)
        ax.plot(draws, 1 + 4/draws, lw=2.2, color=SERIES[0], label="Total variance")
        ax.plot(draws, 4/draws, lw=2.2, color=SERIES[1], label="Within-example contribution")
        ax.axhline(1, ls="--", color=INK["secondary"], label="Between-example floor")
        ax.set(xlabel="Independent draws per example", ylabel="Variance", ylim=(0, 5.4))
        ax.legend()
    elif module == "22":
        corr = np.linspace(-1, 1, 100)
        ax.plot(corr, 0.4 + 0.2*corr, lw=2.4, color=SERIES[0], label="Corrected free coordinate")
        ax.axhline(0.4, color=INK["secondary"], ls=":", label="Original free coordinate")
        ax.axhline(0.3, color=SERIES[1], ls="--", label="Fixed prefix")
        ax.scatter([-0.8, 0, 0.8], [0.24, 0.4, 0.56], color=SERIES[0], zorder=4)
        ax.set(xlabel="Cross-correlation ρ", ylabel="Coordinate value")
        ax.legend()
    elif module == "29":
        from behavior_course.metrics.scores import wilson_ci

        results = Path(__file__).resolve().parents[1] / "experiments" / "results"
        tick_labels = []
        suites = {"spatial": "Spatial", "object": "Object", "goal": "Goal", "10": "LIBERO-10"}
        for i, (suite, name) in enumerate(suites.items()):
            run = next(iter(sorted(results.glob(f"libero_libero_{suite}_t10_*/summary.json"))), None)
            if run is None:
                raise FileNotFoundError(f"No saved LIBERO score for {suite}")
            summary = json.loads(run.read_text())
            wins, episodes = summary["successes"], summary["episodes"]
            low, high = wilson_ci(wins, episodes)
            ax.hlines(i, low, high, color=SERIES[0], lw=2)
            ax.scatter(wins / episodes, i, color=SERIES[1], zorder=3)
            tick_labels.append(f"{name} · {wins}/{episodes}")
        ax.set(xlim=(0.81, 1.003), xlabel="Success proportion · Wilson 95% interval",
               yticks=range(4), yticklabels=tick_labels)
        ax.invert_yaxis()
    elif module == "31":
        from behavior_course.metrics.scores import episode_q_official

        starts = [[True, False, False]]
        scores = [episode_q_official(starts, [[True, True, False]], False),
                  episode_q_official(starts, [[True, True, True]], True)]
        display_pairs(ax, scores, [0, 1], ["Partial episode", "Completed episode"], ("q-score", "Binary success"))
        ax.set(ylim=(0, 1.15), ylabel="Episode score")
    elif module == "33":
        root = Path(__file__).resolve().parents[1]
        run = root / "experiments/results/exp17b_beta_ablation_20261124T225528Z"
        metrics = json.loads((run / "metrics.json").read_text())["per_seed"]
        for i, (before, after) in enumerate(zip(metrics["independent"], metrics["0.5"], strict=True)):
            ax.plot([0, 1], [before["sample_mse_to_true_mean"], after["sample_mse_to_true_mean"]],
                    marker="o", lw=2, color=SERIES[i], label=f"Seed {i}")
        ax.set(xlim=(-0.15, 1.15), xticks=[0, 1], xticklabels=["Independent noise", "β = 0.5"],
               ylabel="Held-out sample MSE")
        ax.legend()
    return fig


def display_pairs(ax, left, right, ticks, labels):
    x = np.arange(len(ticks))
    for offset, values, label, color in ((-0.18, left, labels[0], SERIES[0]), (0.18, right, labels[1], SERIES[1])):
        bars = ax.bar(x + offset, values, 0.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.3g", padding=3, fontsize=9)
    ax.margins(y=0.19)
    ax.set(xticks=x, xticklabels=ticks)
    ax.legend()


def render(save):
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "behavior-chapters"}):
        for module, (_, stages, takeaway) in DIAGRAMS.items():
            alt = " ".join(f"{heading}. {text.replace(chr(10), ' ')}" for heading, text in stages)
            save(diagram(module), f"chapter_{module}_guide", takeaway, alt, f"Chapter {module} worked example",
                 "SCHEMATIC", "diagram", script="scripts/chapter_visuals.py")
        inputs = {
            "29": "experiments/results/libero_*_t10_*/summary.json",
            "33": "experiments/results/exp17b_beta_ablation_20261124T225528Z/metrics.json",
        }
        for module, (_, label, takeaway) in CHARTS.items():
            provenance = inputs.get(module, f"Chapter {module} worked example")
            save(chart(module), f"chapter_{module}_guide", takeaway, takeaway, provenance,
                 label, "chart", script="scripts/chapter_visuals.py")
