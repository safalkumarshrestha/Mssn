"""Part 2: Aggregate 3-seed stats, run forced-merge & sim_gate ablations, regenerate charts."""
from __future__ import annotations
import copy, json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4)

OUTPUT_DIR = Path("/working_dir/c_7eea385b6cdc4630/artifacts/file_generation/ttl=63d/output")
INTER_DIR = Path("/working_dir/c_7eea385b6cdc4630/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(OUTPUT_DIR))

from mssn_modern_llm import ModernMSSN, eval_ppl, get_batch, load_real_corpora

def run_mssn_cl(model, d2_tr, d3_tr, d1_te, d2_te, d3_te, steps_cl=80, bs=16, sl=64):
    device = torch.device("cpu")
    cl_params = [m.values for m in model.get_metaplastic_modules()]
    opt_cl = torch.optim.AdamW(cl_params, lr=1.5e-1, weight_decay=0.0)
    model.lock_all_columns(boost=5.0)
    model.train()
    for _ in range(steps_cl):
        x, y = get_batch(d2_tr, bs, sl, device)
        model.continual_adapt_batch(x, y, opt_cl)
    model.lock_all_columns(boost=5.0)
    model.train()
    for _ in range(steps_cl):
        x, y = get_batch(d3_tr, bs, sl, device)
        model.continual_adapt_batch(x, y, opt_cl)
    return eval_ppl(model, d1_te, bs, sl, device), eval_ppl(model, d2_te, bs, sl, device), eval_ppl(model, d3_te, bs, sl, device)

def main():
    device = torch.device("cpu")
    d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size = load_real_corpora(INTER_DIR)

    # 1. Aggregate 3-seed files
    seeds = [42, 123, 777]
    combined_runs = []
    params = {}
    for s in seeds:
        with open(INTER_DIR / f"q1_seed_{s}_tx.json") as f:
            tx_d = json.load(f)
        with open(INTER_DIR / f"q1_seed_{s}_ssm.json") as f:
            ssm_d = json.load(f)
        params.update(tx_d["params"])
        params.update(ssm_d["params"])
        merged = {}
        merged.update(tx_d["res"])
        merged.update(ssm_d["res"])
        combined_runs.append(merged)

    summary = {}
    for m in combined_runs[0].keys():
        summary[m] = {}
        for metric in ["p1_shk", "f_shk", "delta", "rel_delta", "f_py", "f_js", "avg"]:
            vals = [r[m][metric] for r in combined_runs]
            summary[m][metric] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        for opt_k in ["p2_shk", "p1_time"]:
            if opt_k in combined_runs[0][m]:
                vals = [r[m][opt_k] for r in combined_runs]
                summary[m][opt_k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

    print("=== 3-Seed Aggregated Summary ===")
    for m, d in summary.items():
        print(f"  {m:28s}: P1={d['p1_shk']['mean']:.2f}±{d['p1_shk']['std']:.2f}, Shk={d['f_shk']['mean']:.2f}±{d['f_shk']['std']:.2f} (+{d['delta']['mean']:.2f}, {d['rel_delta']['mean']*100:.1f}%), Py={d['f_py']['mean']:.2f}±{d['f_py']['std']:.2f}, JSON={d['f_js']['mean']:.2f}±{d['f_js']['std']:.2f}, Avg={d['avg']['mean']:.2f}±{d['avg']['std']:.2f}")

    # 2. Forced Column-Merge Stress Test & sim_gate Sensitivity (Seed 42)
    torch.manual_seed(42)
    base_m = ModernMSSN(vocab_size, dim=128, n_layers=4, state_dim=8).to(device)
    opt_m = torch.optim.AdamW(base_m.parameters(), lr=3e-3, weight_decay=0.01)
    base_m.train()
    for _ in range(160):
        x, y = get_batch(d1_tr, 16, 64, device)
        _, loss = base_m(x, y)
        opt_m.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(base_m.parameters(), 1.0); opt_m.step()
    p1_ref = eval_ppl(base_m, d1_te, 16, 64, device)

    print("\n=== Forced Column-Merge Stress Test (Seed 42) ===")
    merge_results = {}
    for max_c in [16, 32, 64, 256]:
        torch.manual_seed(49)
        mc = copy.deepcopy(base_m)
        for mod in mc.get_metaplastic_modules():
            mod.max_columns = max_c
            if mod.keys.shape[0] > max_c:
                mod.keys = mod.keys[:max_c].clone()
                mod.values = nn.Parameter(mod.values.data[:max_c].clone())
                mod.stability = mod.stability[:max_c].clone()
                mod.n_active.fill_(min(int(mod.n_active.item()), max_c))
        f_shk, f_py, f_js = run_mssn_cl(mc, d2_tr, d3_tr, d1_te, d2_te, d3_te)
        merges = sum(int(getattr(mod, "merges", 0)) for mod in mc.get_metaplastic_modules())
        merge_results[str(max_c)] = {"merges": merges, "f_shk": f_shk, "delta": f_shk-p1_ref, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3}
        print(f"  max_cols={max_c:3d}: merges={merges:4d}, Shk={f_shk:.2f} (+{f_shk-p1_ref:.2f}), Py={f_py:.2f}, JSON={f_js:.2f}, Avg={(f_shk+f_py+f_js)/3:.2f}")

    print("\n=== sim_gate Sensitivity Sweep (Seed 42) ===")
    sim_results = {}
    for sg in [0.65, 0.80, 0.90]:
        torch.manual_seed(49)
        mc = copy.deepcopy(base_m)
        for mod in mc.get_metaplastic_modules():
            mod.sim_gate = sg
        f_shk, f_py, f_js = run_mssn_cl(mc, d2_tr, d3_tr, d1_te, d2_te, d3_te)
        sim_results[str(sg)] = {"f_shk": f_shk, "delta": f_shk-p1_ref, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3}
        print(f"  sim_gate={sg:.2f}: Shk={f_shk:.2f} (+{f_shk-p1_ref:.2f}), Py={f_py:.2f}, JSON={f_js:.2f}, Avg={(f_shk+f_py+f_js)/3:.2f}")

    with open(INTER_DIR / "q1_results.json", "w") as f:
        json.dump({"params": params, "summary": summary, "merge_stress": merge_results, "sim_gate_sweep": sim_results}, f, indent=2)

    # Regenerate Figure 1: mssn_sota_baselines.png
    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    plot_methods = [
        ("Transformer + EWC", "TX + EWC", "#64748B"),
        ("Transformer + LoRA (r=8)", "TX + LoRA", "#94A3B8"),
        ("Transformer + Replay (15%)", "TX + Replay\n(15%)", "#475569"),
        ("SSM-Only + EWC", "SSM + EWC\n(No Meta)", "#0284C7"),
        ("ModernMSSN (Zero Replay)", "ModernMSSN\n(Zero Replay)", "#0F766E"),
    ]
    labels = [p[1] for p in plot_methods]
    colors = [p[2] for p in plot_methods]
    avgs = [summary[p[0]]["avg"]["mean"] for p in plot_methods]
    avg_stds = [summary[p[0]]["avg"]["std"] for p in plot_methods]
    dels = [summary[p[0]]["delta"]["mean"] for p in plot_methods]
    del_stds = [summary[p[0]]["delta"]["std"] for p in plot_methods]

    x = np.arange(len(labels))
    b1 = ax1.bar(x, avgs, yerr=avg_stds, capsize=4, width=0.56, color=colors, error_kw={"ecolor": "#0F172A", "lw": 1.1})
    for bar, val, std in zip(b1, avgs, avg_stds):
        ax1.text(bar.get_x() + bar.get_width()/2, val + std + 1.0, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("3-Domain Average Perplexity (Lower is Better)", fontsize=9.5)
    ax1.set_title("Overall 3-Domain Perplexity (3-Seed Mean ± Std)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(a+s for a, s in zip(avgs, avg_stds)) * 1.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    colors2 = ["#DC2626", "#EA580C", "#D97706", "#0284C7", "#0F766E"]
    b2 = ax2.bar(x, dels, yerr=del_stds, capsize=4, width=0.56, color=colors2, error_kw={"ecolor": "#0F172A", "lw": 1.1})
    for bar, val, std in zip(b2, dels, del_stds):
        ax2.text(bar.get_x() + bar.get_width()/2, val + std + 1.2, f"+{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Domain 1 Forgetting Delta (PPL Increase)", fontsize=9.5)
    ax2.set_title("Catastrophic Forgetting on Domain 1 (Lower is Better)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(d+s for d, s in zip(dels, del_stds)) * 1.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("ModernMSSN vs. SOTA Continual Learning & SSM Baselines (3 Seeds, CPU)", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    for p in [INTER_DIR / "mssn_sota_baselines.png", OUTPUT_DIR / "mssn_sota_baselines.png"]:
        plt.savefig(p, dpi=220)
    plt.close(fig)

    # Regenerate Figure 2: mssn_3domain_benchmark.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    tx_a = summary["Transformer + AdamW"]
    ms_a = summary["ModernMSSN (Zero Replay)"]
    domains = ["Shakespeare\n(Domain 1)", "Python Code\n(Domain 2)", "Structured JSON\n(Domain 3)", "3-Domain\nAverage"]
    tx_ppl = [tx_a["f_shk"]["mean"], tx_a["f_py"]["mean"], tx_a["f_js"]["mean"], tx_a["avg"]["mean"]]
    tx_err = [tx_a["f_shk"]["std"], tx_a["f_py"]["std"], tx_a["f_js"]["std"], tx_a["avg"]["std"]]
    ms_ppl = [ms_a["f_shk"]["mean"], ms_a["f_py"]["mean"], ms_a["f_js"]["mean"], ms_a["avg"]["mean"]]
    ms_err = [ms_a["f_shk"]["std"], ms_a["f_py"]["std"], ms_a["f_js"]["std"], ms_a["avg"]["std"]]

    xd = np.arange(len(domains)); w = 0.35
    b1 = ax1.bar(xd - w/2, tx_ppl, yerr=tx_err, capsize=3, width=w, color="#94A3B8", label="Causal Transformer (AdamW)")
    b2 = ax1.bar(xd + w/2, ms_ppl, yerr=ms_err, capsize=3, width=w, color="#0F766E", label="ModernMSSN (Zero Replay)")
    for bar, std in zip(b1, tx_err):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + std + 1.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#475569", fontweight="bold")
    for bar, std in zip(b2, ms_err):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + std + 1.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#0F766E", fontweight="bold")
    ax1.set_xticks(xd); ax1.set_xticklabels(domains, fontsize=9)
    ax1.set_ylabel("Held-Out Perplexity (Lower is Better)", fontsize=9.5)
    ax1.set_title("Final Perplexity After Sequential 3-Domain Training", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(t+e for t, e in zip(tx_ppl, tx_err)) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    phases = ["Phase 1\n(Shakespeare)", "Phase 2\n(+Python)", "Phase 3\n(+JSON)"]
    tx_traj = [tx_a["p1_shk"]["mean"], tx_a["p2_shk"]["mean"], tx_a["f_shk"]["mean"]]
    ms_traj = [ms_a["p1_shk"]["mean"], ms_a["p2_shk"]["mean"], ms_a["f_shk"]["mean"]]
    px = np.arange(len(phases))
    ax2.plot(px, tx_traj, marker="o", linewidth=2.4, markersize=7, color="#DC2626", label=f"Causal Transformer (+{tx_a['delta']['mean']:.2f} forgetting)")
    ax2.plot(px, ms_traj, marker="s", linewidth=2.4, markersize=7, color="#0F766E", label=f"ModernMSSN (+{ms_a['delta']['mean']:.2f} forgetting)")
    for i, (tv, mv) in enumerate(zip(tx_traj, ms_traj)):
        ax2.text(i, tv + 1.8, f"{tv:.2f}", ha="center", va="bottom", fontsize=8.5, color="#DC2626", fontweight="bold")
        ax2.text(i, mv - 4.5 if i == 0 else mv + 1.8, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.5, color="#0F766E", fontweight="bold")
    ax2.set_xticks(px); ax2.set_xticklabels(phases, fontsize=9)
    ax2.set_ylabel("Domain 1 (Shakespeare) Perplexity", fontsize=9.5)
    ax2.set_title("Catastrophic Forgetting Trajectory (3-Seed Mean)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(tx_traj) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("ModernMSSN vs. Vanilla Causal Transformer — 3-Seed Continual Benchmark", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    for p in [INTER_DIR / "mssn_3domain_benchmark.png", OUTPUT_DIR / "mssn_3domain_benchmark.png"]:
        plt.savefig(p, dpi=220)
    plt.close(fig)
    print("\nSaved q1_results.json and updated both PNG figures!")

if __name__ == "__main__":
    main()
