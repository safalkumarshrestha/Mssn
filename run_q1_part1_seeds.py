"""Part 1: 3-seed Q1 benchmark (Transformer baselines, SSM-only ablations, ModernMSSN)."""
from __future__ import annotations
import argparse, copy, json, sys, time
from pathlib import Path
import torch
import torch.nn as nn

torch.set_num_threads(4)

OUTPUT_DIR = Path("/working_dir/c_7eea385b6cdc4630/artifacts/file_generation/ttl=63d/output")
INTER_DIR = Path("/working_dir/c_7eea385b6cdc4630/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(OUTPUT_DIR))

from mssn_modern_llm import ModernMSSN, TransformerBaseline, eval_ppl, get_batch, load_real_corpora
from mssn_sota_cl_baselines import attach_lora, compute_fisher, ewc_penalty

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def train_steps(model, opt, data, steps, bs, sl, device, anchors=None, lam=400.0):
    model.train()
    for _ in range(steps):
        x, y = get_batch(data, bs, sl, device)
        _, loss = model(x, y)
        if anchors:
            loss = loss + ewc_penalty(model, anchors, lam=lam)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

def run_mssn_cl(model, d2_tr, d3_tr, d1_te, d2_te, d3_te, steps_cl, bs, sl, device):
    cl_params = [m.values for m in model.get_metaplastic_modules()]
    opt_cl = torch.optim.AdamW(cl_params, lr=1.5e-1, weight_decay=0.0)
    model.lock_all_columns(boost=5.0)
    model.train()
    for _ in range(steps_cl):
        x, y = get_batch(d2_tr, bs, sl, device)
        model.continual_adapt_batch(x, y, opt_cl)
    p2_shk = eval_ppl(model, d1_te, bs, sl, device)

    model.lock_all_columns(boost=5.0)
    model.train()
    for _ in range(steps_cl):
        x, y = get_batch(d3_tr, bs, sl, device)
        model.continual_adapt_batch(x, y, opt_cl)

    return p2_shk, eval_ppl(model, d1_te, bs, sl, device), eval_ppl(model, d2_te, bs, sl, device), eval_ppl(model, d3_te, bs, sl, device)

def run_seed(seed, family, d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size, dim=128, layers=4, steps_p1=160, steps_cl=80, bs=16, sl=64):
    device = torch.device("cpu")
    results = {}
    base_tx, base_mssn = None, None

    if family == "tx":
        torch.manual_seed(seed)
        base_tx = TransformerBaseline(vocab_size, dim=dim, n_layers=layers).to(device)
        opt_tx = torch.optim.AdamW(base_tx.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        train_steps(base_tx, opt_tx, d1_tr, steps_p1, bs, sl, device)
        tx_p1_t = time.perf_counter() - t0
        tx_p1 = eval_ppl(base_tx, d1_te, bs, sl, device)

        # 1a. TX + AdamW
        torch.manual_seed(seed + 1)
        m = copy.deepcopy(base_tx)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        train_steps(m, opt, d2_tr, steps_cl, bs, sl, device)
        p2_shk = eval_ppl(m, d1_te, bs, sl, device)
        train_steps(m, opt, d3_tr, steps_cl, bs, sl, device)
        f_shk, f_py, f_js = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        results["Transformer + AdamW"] = {"p1_shk": tx_p1, "p2_shk": p2_shk, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-tx_p1, "rel_delta": (f_shk-tx_p1)/tx_p1, "p1_time": tx_p1_t}

        # 1b. TX + EWC
        torch.manual_seed(seed + 2)
        m = copy.deepcopy(base_tx)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        anc = [({n: p.detach().clone() for n, p in m.named_parameters()}, compute_fisher(m, d1_tr, bs, sl, device, samples=6))]
        train_steps(m, opt, d2_tr, steps_cl, bs, sl, device, anchors=anc, lam=400.0)
        anc.append(({n: p.detach().clone() for n, p in m.named_parameters()}, compute_fisher(m, d2_tr, bs, sl, device, samples=6)))
        train_steps(m, opt, d3_tr, steps_cl, bs, sl, device, anchors=anc, lam=400.0)
        f_shk, f_py, f_js = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        results["Transformer + EWC"] = {"p1_shk": tx_p1, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-tx_p1, "rel_delta": (f_shk-tx_p1)/tx_p1}

        # 1c. TX + LoRA
        torch.manual_seed(seed + 3)
        m = copy.deepcopy(base_tx)
        lp = attach_lora(m, rank=8)
        opt = torch.optim.AdamW(lp, lr=2e-3, weight_decay=0.01)
        train_steps(m, opt, d2_tr, steps_cl, bs, sl, device)
        train_steps(m, opt, d3_tr, steps_cl, bs, sl, device)
        f_shk, f_py, f_js = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        results["Transformer + LoRA (r=8)"] = {"p1_shk": tx_p1, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-tx_p1, "rel_delta": (f_shk-tx_p1)/tx_p1}

        # 1d. TX + Replay
        torch.manual_seed(seed + 4)
        m = copy.deepcopy(base_tx)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        m.train()
        for step in range(steps_cl):
            x, y = get_batch(d1_tr if step % 7 == 0 else d2_tr, bs, sl, device)
            _, loss = m(x, y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.train()
        for step in range(steps_cl):
            buf = (d1_tr if (step // 7) % 2 == 0 else d2_tr) if step % 7 == 0 else d3_tr
            x, y = get_batch(buf, bs, sl, device)
            _, loss = m(x, y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        f_shk, f_py, f_js = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        results["Transformer + Replay (15%)"] = {"p1_shk": tx_p1, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-tx_p1, "rel_delta": (f_shk-tx_p1)/tx_p1}

    if family == "ssm":
        torch.manual_seed(seed)
        base_mssn = ModernMSSN(vocab_size, dim=dim, n_layers=layers, state_dim=8).to(device)
        opt_m = torch.optim.AdamW(base_mssn.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        train_steps(base_mssn, opt_m, d1_tr, steps_p1, bs, sl, device)
        mssn_p1_t = time.perf_counter() - t0
        mssn_p1 = eval_ppl(base_mssn, d1_te, bs, sl, device)

        # 2a. SSM-Only + AdamW
        torch.manual_seed(seed + 5)
        m = copy.deepcopy(base_mssn)
        sp = [p for n, p in m.named_parameters() if "metaplastic" not in n]
        opt = torch.optim.AdamW(sp, lr=2e-3, weight_decay=0.01)
        train_steps(m, opt, d2_tr, steps_cl, bs, sl, device)
        train_steps(m, opt, d3_tr, steps_cl, bs, sl, device)
        f_shk, f_py, f_js = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        results["SSM-Only + AdamW"] = {"p1_shk": mssn_p1, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-mssn_p1, "rel_delta": (f_shk-mssn_p1)/mssn_p1}

        # 2b. SSM-Only + EWC
        torch.manual_seed(seed + 6)
        m = copy.deepcopy(base_mssn)
        for mod in m.get_metaplastic_modules():
            mod.values.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-3, weight_decay=0.01)
        anc = [({n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}, compute_fisher(m, d1_tr, bs, sl, device, samples=6))]
        train_steps(m, opt, d2_tr, steps_cl, bs, sl, device, anchors=anc, lam=400.0)
        anc.append(({n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}, compute_fisher(m, d2_tr, bs, sl, device, samples=6)))
        train_steps(m, opt, d3_tr, steps_cl, bs, sl, device, anchors=anc, lam=400.0)
        f_shk, f_py, f_js = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        results["SSM-Only + EWC"] = {"p1_shk": mssn_p1, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-mssn_p1, "rel_delta": (f_shk-mssn_p1)/mssn_p1}

        # 2c. ModernMSSN
        torch.manual_seed(seed + 7)
        m = copy.deepcopy(base_mssn)
        p2_shk, f_shk, f_py, f_js = run_mssn_cl(m, d2_tr, d3_tr, d1_te, d2_te, d3_te, steps_cl, bs, sl, device)
        results["ModernMSSN (Zero Replay)"] = {"p1_shk": mssn_p1, "p2_shk": p2_shk, "f_shk": f_shk, "f_py": f_py, "f_js": f_js, "avg": (f_shk+f_py+f_js)/3, "delta": f_shk-mssn_p1, "rel_delta": (f_shk-mssn_p1)/mssn_p1, "p1_time": mssn_p1_t}

    return results, base_tx, base_mssn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--family", choices=["tx", "ssm"], required=True)
    args = ap.parse_args()
    d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size = load_real_corpora(INTER_DIR)
    t0 = time.perf_counter()
    res, b_tx, b_mssn = run_seed(args.seed, args.family, d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size)
    print(f"Seed {args.seed} ({args.family}) finished in {time.perf_counter()-t0:.1f}s", flush=True)
    for k, v in res.items():
        print(f"  {k:28s}: P1={v['p1_shk']:.2f}, Shk={v['f_shk']:.2f} (+{v['delta']:.2f}), Py={v['f_py']:.2f}, JSON={v['f_js']:.2f}, Avg={v['avg']:.2f}", flush=True)
    params = {}
    if b_tx is not None:
        params["tx"] = count_params(b_tx)
    if b_mssn is not None:
        params["mssn_total"] = count_params(b_mssn)
        params["mssn_base"] = sum(p.numel() for n, p in b_mssn.named_parameters() if "metaplastic" not in n)
    with open(INTER_DIR / f"q1_seed_{args.seed}_{args.family}.json", "w") as f:
        json.dump({"params": params, "res": res}, f, indent=2)

if __name__ == "__main__":
    main()
