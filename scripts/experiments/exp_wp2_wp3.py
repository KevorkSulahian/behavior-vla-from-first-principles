"""Work Package 2/3 toy experiments (all SYNTHETIC, TOY_ANALOGUE).

  uv run python scripts/experiments/exp_wp2_wp3.py [shortcut|beta|gradvar|kvmix|inpaint|compress|all]

Each experiment writes experiments/results/<name>_<ts>/ (config, env, commits, hardware, seeds,
logs, metrics, timings, artifacts manifest, notes) and figures to artifacts/figures/exp_*.svg.
"""

from __future__ import annotations

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from behavior_course.attention.core import KVMix  # noqa: E402
from behavior_course.experiments import ROOT, Run  # noqa: E402
from behavior_course.flow import fm  # noqa: E402
from behavior_course.flow.toy_tasks import ChunkTask  # noqa: E402
from behavior_course.inpainting import correlated as IP  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FIG = ROOT / "artifacts" / "figures"


def label(ax, txt="SYNTHETIC"):
    ax.text(0.99, 0.01, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="white",
            bbox=dict(boxstyle="round", fc="#c0392b", ec="none"))


# ------------------------------------------------------------------------- M17 part 1-3
def exp_shortcut():
    cfg = {"rhos": [0.9, 0.99, 0.9999], "ts": np.round(np.linspace(0.1, 0.95, 18), 3).tolist(), "n": 4000, "horizon": 30}
    with Run("exp17a_shortcut", cfg, notes="Smoothing shortcut: denoise x_t without the observation. SYNTHETIC; motivated by transcript 36:07-41:35 (C-TOY-001).") as r:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        res = {}
        for ax, rho in zip(axes, cfg["rhos"], strict=True):
            for corr, ls in [(False, "-"), (True, "--")]:
                ys = [fm.shortcut_mse(rho, t, corr, n=cfg["n"])["mse_shortcut"] for t in cfg["ts"]]
                res[f"rho={rho},correlated={corr}"] = ys
                ax.plot(cfg["ts"], ys, ls, label=("correlated" if corr else "independent") + " noise")
            ax.axhline(1.0, color="#999", lw=0.8); ax.set_title(f"adjacent corr ρ={rho}"); ax.set_xlabel("flow time t (1 = noise)")
            label(ax)
        axes[0].set_ylabel("MSE of shortcut estimate\n(1.0 = knows nothing)"); axes[0].legend(fontsize=8)
        fig.suptitle("Without looking at the observation, smoothing x_t recovers the action — unless the noise is correlated too")
        fig.savefig(FIG / "exp_shortcut.svg", bbox_inches="tight"); plt.close(fig)
        r.artifact(FIG / "exp_shortcut.svg", "shortcut MSE vs t")
        for k, v in res.items():
            r.metric(k, v)
        r.metric("rho=0.9999,t=0.5", {"independent": fm.shortcut_mse(0.9999, 0.5, False), "correlated": fm.shortcut_mse(0.9999, 0.5, True)})


# ------------------------------------------------------------------------- M17 ablation
def _train(task, L, steps, seed, K=1, batch=512):
    torch.manual_seed(seed)
    model = fm.VelocityMLP(60, cond_dim=2, hidden=256).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        a, c = task.sample(batch)
        loss = sum(fm.fm_loss(model, a, torch.randn(batch, 60, device=DEV) @ L.T, fm.sample_time(batch).to(DEV), c) for _ in range(K)) / K
        opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def _eval(task, model, L, n=4000, seed=123):
    torch.manual_seed(seed)
    a, c = task.sample(n)
    x = fm.sample(model, torch.randn(n, 60, device=DEV) @ L.T, 20, c)
    mse_mean = float(((x - task.target_mean(c)) ** 2).mean())
    # conditioning dependence: how much predicted velocity changes if the observation is swapped
    out = {}
    for t in (0.3, 0.6, 0.9):
        tt = torch.full((n,), t, device=DEV)
        x_t = t * (torch.randn(n, 60, device=DEV) @ L.T) + (1 - t) * a
        v1, v2 = model(x_t, tt, c), model(x_t, tt, c[torch.randperm(n)])
        out[f"cond_dependence_t{t}"] = float(((v1 - v2) ** 2).mean() / (v1**2).mean())
    return {"sample_mse_to_true_mean": mse_mean, **out}


def exp_beta():
    cfg = {"noise": ["independent", 0.25, 0.5, 0.75, 1.0], "seeds": [0, 1, 2], "steps": 3000, "batch": 512, "device": DEV}
    with Run("exp17b_beta_ablation", cfg, notes="Correlated-noise ablation on a SYNTHETIC conditional chunk task (H=30, D=2). Identical model/data/optimizer/steps/seeds; only the noise covariance changes. PROPOSED_ABLATION analogue of C-CORR-003; says nothing about PiBehavior performance.") as r:
        task = ChunkTask(DEV)
        rows = {}
        for nz in cfg["noise"]:
            L = task.noise_L(None if nz == "independent" else nz)
            ms = []
            for s in cfg["seeds"]:
                t0 = time.perf_counter(); m = _train(task, L, cfg["steps"], s); dt = time.perf_counter() - t0
                e = _eval(task, m, L); e["train_s"] = dt; ms.append(e)
                print(nz, s, e)
            rows[str(nz)] = ms
        r.metric("per_seed", rows)
        keys = ["sample_mse_to_true_mean", "cond_dependence_t0.3", "cond_dependence_t0.6", "cond_dependence_t0.9"]
        summ = {k: {nz: (float(np.mean([m[k] for m in v])), float(np.std([m[k] for m in v]))) for nz, v in rows.items()} for k in keys}
        r.metric("summary_mean_std", summ)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        xs = list(rows)
        for ax, k in zip(axes, ["sample_mse_to_true_mean", "cond_dependence_t0.9"], strict=True):
            mu = [summ[k][x][0] for x in xs]; sd = [summ[k][x][1] for x in xs]
            ax.bar(xs, mu, yerr=sd, color="#4C78A8"); ax.set_title(k); ax.set_xlabel("noise (β)"); label(ax)
        fig.savefig(FIG / "exp_beta_ablation.svg", bbox_inches="tight"); plt.close(fig)
        r.artifact(FIG / "exp_beta_ablation.svg")


# ------------------------------------------------------------------------- M19
class Encoder(nn.Module):  # deliberately expensive "VLM" stand-in
    def __init__(self, d_in=256, w=2048, d_out=256, depth=6):
        super().__init__()
        layers = [nn.Linear(d_in, w), nn.GELU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(w, w), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Linear(w, d_out))

    def forward(self, x):
        return self.net(x)


def exp_gradvar():
    cfg = {"K": [1, 2, 4, 8, 15], "batch": 64, "train_steps": 600, "reps": 25, "device": DEV}
    with Run("exp19_multisample_fm", cfg, notes="One expensive encoder pass, K cheap flow-head passes with fresh (t, eps). SYNTHETIC analogue of num_flow_samples=15 (C-FLOW-003).") as r:
        task = ChunkTask(DEV)
        proj = torch.randn(2, 256, device=DEV)
        L = task.noise_L(0.5)
        out = {}
        for K in cfg["K"]:
            torch.manual_seed(0)
            enc, head = Encoder().to(DEV), fm.VelocityMLP(60, cond_dim=256, hidden=256).to(DEV)
            params = list(enc.parameters()) + list(head.parameters())
            a, c = task.sample(cfg["batch"])
            obs = torch.tanh(c @ proj)
            gs = []
            for _ in range(cfg["reps"]):
                for p in params:
                    p.grad = None
                f = enc(obs)
                loss = sum(fm.fm_loss(head, a, torch.randn_like(a) @ L.T, fm.sample_time(len(a)).to(DEV), f) for _ in range(K)) / K
                loss.backward()
                gs.append(torch.cat([p.grad.flatten() for p in head.parameters()]))
            gvar = float(torch.stack(gs).var(0).sum())
            # training: loss after fixed steps and per wall-clock
            torch.manual_seed(1)
            enc, head = Encoder().to(DEV), fm.VelocityMLP(60, cond_dim=256, hidden=256).to(DEV)
            opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=3e-4)
            for _ in range(30):  # warm-up (CUDA context, kernels) excluded from timing
                a, c = task.sample(cfg["batch"]); f = enc(torch.tanh(c @ proj))
                (sum(fm.fm_loss(head, a, torch.randn_like(a) @ L.T, fm.sample_time(len(a)).to(DEV), f) for _ in range(K)) / K).backward()
            opt.zero_grad()
            torch.manual_seed(1)
            enc, head = Encoder().to(DEV), fm.VelocityMLP(60, cond_dim=256, hidden=256).to(DEV)
            opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=3e-4)
            if DEV == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0, curve = time.perf_counter(), []
            for _ in range(cfg["train_steps"]):
                a, c = task.sample(cfg["batch"])
                f = enc(torch.tanh(c @ proj))
                loss = sum(fm.fm_loss(head, a, torch.randn_like(a) @ L.T, fm.sample_time(len(a)).to(DEV), f) for _ in range(K)) / K
                opt.zero_grad(); loss.backward(); opt.step()
                curve.append(float(loss.detach()))
            if DEV == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            mem = torch.cuda.max_memory_allocated() / 2**20 if DEV == "cuda" else None
            with torch.no_grad():
                ev = _eval_head(task, enc, head, proj, L)
            out[K] = {"head_grad_var": gvar, "s_per_step": dt / cfg["train_steps"], "peak_mem_mib": mem,
                      "final_loss_ma50": float(np.mean(curve[-50:])), "eval_sample_mse": ev, "curve": curve}
            print(K, {k: v for k, v in out[K].items() if k != "curve"})
        r.metric("by_K", {k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in out.items()})
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        Ks = cfg["K"]
        axes[0].loglog(Ks, [out[k]["head_grad_var"] for k in Ks], "o-"); axes[0].loglog(Ks, [out[1]["head_grad_var"] / k for k in Ks], "k:", label="1/K")
        axes[0].set_title("flow-head gradient variance"); axes[0].set_xlabel("K"); axes[0].legend()
        axes[1].plot(Ks, [out[k]["s_per_step"] * 1000 for k in Ks], "o-"); axes[1].set_title("ms / training step"); axes[1].set_xlabel("K")
        for k in Ks:
            cur = np.convolve(out[k]["curve"], np.ones(25) / 25, "valid")
            axes[2].plot(np.arange(len(cur)) * out[k]["s_per_step"], cur, label=f"K={k}")
        axes[2].set_title("loss vs wall-clock (s)"); axes[2].legend(fontsize=7)
        for ax in axes:
            label(ax)
        fig.savefig(FIG / "exp_multisample.svg", bbox_inches="tight"); plt.close(fig)
        r.artifact(FIG / "exp_multisample.svg")


@torch.no_grad()
def _eval_head(task, enc, head, proj, L, n=2000):
    torch.manual_seed(7)
    a, c = task.sample(n)
    f = enc(torch.tanh(c @ proj))
    x = fm.sample(head, torch.randn(n, 60, device=DEV) @ L.T, 20, f)
    return float(((x - task.target_mean(c)) ** 2).mean())


# ------------------------------------------------------------------------- M18
def exp_kvmix():
    """Tiny 3-layer encoder + 2-layer expert. The target depends on a feature that is linearly
    available in encoder layer 1 but scrambled by later layers; KVMix can learn to route it."""
    cfg = {"steps": 1500, "layers": 3, "d": 32, "device": DEV}
    with Run("exp18_kvmix", cfg, notes="Mixed-layer KV toy. Identity init reproduces baseline (asserted); learned coefficients plotted. SYNTHETIC.") as r:
        torch.manual_seed(0)
        T, d = 8, cfg["d"]
        enc_layers = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 64, batch_first=True, dropout=0.0) for _ in range(3)).to(DEV)
        for p in enc_layers.parameters():
            p.requires_grad_(False)
        emb = nn.Linear(4, d).to(DEV)
        for p in emb.parameters():
            p.requires_grad_(False)

        class Expert(nn.Module):
            def __init__(self, mix):
                super().__init__()
                self.mix = KVMix(3, 1, d) if mix else None
                self.q = nn.Parameter(torch.randn(2, d) * 0.1)
                self.kv = nn.ModuleList(nn.Linear(d, 2 * d) for _ in range(3))
                self.out = nn.Linear(2 * d, 1)

            def forward(self, hs):  # hs: list of 3 layer outputs [B,T,d]
                k = torch.stack([self.kv[i](hs[i])[..., :d] for i in range(3)])[:, :, :, None]  # [L,B,T,1,d]
                v = torch.stack([self.kv[i](hs[i])[..., d:] for i in range(3)])[:, :, :, None]
                if self.mix is not None:
                    k, v = self.mix(k, v)
                outs = []
                for j, layer in enumerate((1, 2)):  # expert layers aligned to VLM layers 2 and 3 (pi0.5 style)
                    att = (self.q[j] @ k[layer, :, :, 0].transpose(1, 2)).softmax(-1)  # [B,T]
                    outs.append((att[:, None] @ v[layer, :, :, 0])[:, 0])
                return self.out(torch.cat(outs, -1))[:, 0]

        def batch(B=256):
            x = torch.randn(B, T, 4, device=DEV)
            h = emb(x); hs = []
            for lyr in enc_layers:
                h = lyr(h); hs.append(h)
            y = x[:, :, 0].mean(1) * 3  # simple function of the raw input
            return hs, y

        res = {}
        for mix in (False, True):
            torch.manual_seed(1)
            ex = Expert(mix).to(DEV)
            if mix:
                hs, _ = batch(8)
                base = Expert(False).to(DEV); base.load_state_dict({k: v for k, v in ex.state_dict().items() if not k.startswith("mix")})
                assert torch.allclose(ex(hs), base(hs)), "identity init must equal baseline"
            opt = torch.optim.Adam(ex.parameters(), lr=3e-3)
            for _ in range(cfg["steps"]):
                hs, y = batch(); loss = ((ex(hs) - y) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                hs, y = batch(4096); res[f"mix={mix}"] = float(((ex(hs) - y) ** 2).mean())
            if mix:
                kc = ex.mix.k_coeffs.detach().cpu().numpy(); vc = ex.mix.v_coeffs.detach().cpu().numpy()
        r.metric("test_mse", res); r.metric("k_coeffs", kc.tolist()); r.metric("v_coeffs", vc.tolist())
        print(res)
        fig, axes = plt.subplots(1, 2, figsize=(7, 3))
        for ax, M, t in zip(axes, [kc, vc], ["K coeffs", "V coeffs"], strict=True):
            im = ax.imshow(M, cmap="RdBu_r", vmin=-1.5, vmax=1.5); ax.set_title(t); ax.set_xlabel("source VLM layer"); ax.set_ylabel("dest layer")
            for (i, j), val in np.ndenumerate(M):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
            label(ax)
        fig.colorbar(im, ax=axes, fraction=0.03)
        fig.savefig(FIG / "exp_kvmix_coeffs.svg", bbox_inches="tight"); plt.close(fig)
        r.artifact(FIG / "exp_kvmix_coeffs.svg")


# ------------------------------------------------------------------------- M21-22
def exp_inpaint():
    cfg = {"chunks": 12, "steps": 3000, "beta": 0.5, "exec": 26, "keep": 4, "device": DEV}
    with Run("exp22_inpainting", cfg, notes="Rolling chunk generation with a trained SYNTHETIC conditional FM model: independent chunks vs hard prefix inpainting vs correlation-aware inpainting (t>0.3). Measures boundary jumps.") as r:
        task = ChunkTask(DEV)
        L = task.noise_L(cfg["beta"])
        model = _train(task, L, cfg["steps"], 0)
        Sig = (L @ L.T).cpu().numpy()
        O, U = IP.index_sets(cfg["keep"], 2, 30, 2)
        M = IP.correction_matrix(Sig, O, U)
        rng = np.random.default_rng(0)
        c = torch.tensor(rng.standard_normal((1, 2)), dtype=torch.float32, device=DEV)

        def vfn(x, t):
            with torch.no_grad():
                xt = torch.tensor(x, dtype=torch.float32, device=DEV)
                return model(xt, torch.full((x.shape[0],), t, device=DEV), c).cpu().numpy()

        results = {}
        for mode in ("independent", "hard_prefix_only", "correlation_aware"):
            torch.manual_seed(0); rng = np.random.default_rng(0)
            prev_tail, prev_next, jumps, execd = None, None, [], []
            for _ in range(cfg["chunks"]):
                noise = (torch.randn(1, 60, device=DEV) @ L.T).cpu().numpy().astype(float)
                if prev_tail is None or mode == "independent":
                    x, _ = IP.sample_with_inpainting(vfn, noise, None, O, U, None)
                else:
                    x, _ = IP.sample_with_inpainting(vfn, noise, prev_tail, O, U, M if mode == "correlation_aware" else None)
                chunk = x.reshape(30, 2)
                if execd:
                    jumps.append(float(np.linalg.norm(chunk[0] - prev_next)))
                execd.append(chunk[: cfg["exec"]])
                prev_next = chunk[cfg["exec"]]
                prev_tail = chunk[cfg["exec"]: cfg["exec"] + cfg["keep"]].reshape(1, -1)
            traj = np.concatenate(execd)
            results[mode] = {"mean_boundary_jump": float(np.mean(jumps)), "max_boundary_jump": float(np.max(jumps)),
                             "mean_abs_jerk": float(np.abs(IP.jerk(traj)).mean())}
            plt.plot(traj[:, 0], label=mode)
        print(results)
        r.metric("by_mode", results)
        plt.title("Rolling chunks, dim 0 (normalised units)"); plt.xlabel("executed step"); plt.legend(fontsize=8); label(plt.gca())
        plt.savefig(FIG / "exp_inpainting.svg", bbox_inches="tight"); plt.close()
        r.artifact(FIG / "exp_inpainting.svg")


# ------------------------------------------------------------------------- M23
def exp_compress():
    from scipy.interpolate import interp1d
    cfg = {"n_exec": 26, "n_steps": 20}
    with Run("exp23_compression", cfg, notes="26->20 resampling: nearest vs linear vs cubic on a SYNTHETIC smooth joint trajectory.") as r:
        t = np.linspace(0, 1, 26)
        y = 0.3 * np.sin(2 * np.pi * 0.8 * t) + 0.1 * t**2
        dst = np.linspace(0, 25, 20)
        truth = 0.3 * np.sin(2 * np.pi * 0.8 * dst / 25) + 0.1 * (dst / 25) ** 2
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
        res = {}
        for kind in ("nearest", "linear", "cubic"):
            z = interp1d(np.arange(26), y, kind=kind)(dst)
            dtt = 1 / 30
            vel, acc, jrk = np.diff(z) / dtt, np.diff(z, 2) / dtt**2, np.diff(z, 3) / dtt**3
            res[kind] = {"max_dev_from_true_path": float(np.abs(z - truth).max()), "mean_abs_jerk": float(np.abs(jrk).mean())}
            for ax, s in zip(axes, [z, vel, acc, jrk], strict=True):
                ax.plot(s, ".-", label=kind)
        for ax, ttl in zip(axes, ["position", "velocity", "acceleration", "jerk"], strict=True):
            ax.set_title(ttl); label(ax)
        axes[0].legend(fontsize=8)
        fig.savefig(FIG / "exp_compression.svg", bbox_inches="tight"); plt.close(fig)
        r.artifact(FIG / "exp_compression.svg"); r.metric("by_kind", res); r.metric("speedup", 26 / 20)
        print(res)


EXPS = {"shortcut": exp_shortcut, "beta": exp_beta, "gradvar": exp_gradvar, "kvmix": exp_kvmix,
        "inpaint": exp_inpaint, "compress": exp_compress}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    for name, f in EXPS.items():
        if "all" in which or name in which:
            print(f"=== {name}"); f()
