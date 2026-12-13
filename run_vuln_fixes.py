"""
run_vuln_fixes.py — Experiments closing all Q1 reviewer vulnerabilities:
  part1: 1.94M-param Transformer (3 seeds), Matched-P1 Transformer (320 steps), EWC lambda sweep
  part2: ModernMSSN w/ post-AdamW plasticity (3 seeds), TX+Replay on Scrambled Vocab, PyTorch 512-BPE run
"""
from __future__ import annotations
import argparse, copy, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4)

OUTPUT_DIR = Path("/working_dir/c_7eea385b6cdc4630/artifacts/file_generation/ttl=63d/output")
INTER_DIR = Path("/working_dir/c_7eea385b6cdc4630/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(OUTPUT_DIR))

from mssn_modern_llm import ModernMSSN, TransformerBaseline, eval_ppl, get_batch, load_real_corpora
from mssn_sota_cl_baselines import compute_fisher, ewc_penalty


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


def run_part1(d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size):
    device = torch.device("cpu")
    bs, sl, steps_p1, steps_cl = 16, 64, 160, 80

    # 1. Capacity-Matched 1.94M Transformer (dim=192, L=4) across 3 seeds
    tx19_runs = {"Transformer-1.9M + AdamW": [], "Transformer-1.9M + Replay (15%)": []}
    for s in [42, 123, 777]:
        t0 = time.perf_counter()
        torch.manual_seed(s)
        base = TransformerBaseline(vocab_size, dim=192, n_layers=4).to(device)
        opt = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=0.01)
        train_steps(base, opt, d1_tr, steps_p1, bs, sl, device)
        p1 = eval_ppl(base, d1_te, bs, sl, device)

        # AdamW
        m = copy.deepcopy(base)
        om = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        train_steps(m, om, d2_tr, steps_cl, bs, sl, device)
        train_steps(m, om, d3_tr, steps_cl, bs, sl, device)
        f1, f2, f3 = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        tx19_runs["Transformer-1.9M + AdamW"].append({"p1": p1, "f1": f1, "delta": f1-p1, "rel": (f1-p1)/p1, "f2": f2, "f3": f3, "avg": (f1+f2+f3)/3})

        # Replay 15%
        m = copy.deepcopy(base)
        om = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        m.train()
        for step in range(steps_cl):
            x, y = get_batch(d1_tr if step % 7 == 0 else d2_tr, bs, sl, device)
            _, loss = m(x, y); om.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); om.step()
        m.train()
        for step in range(steps_cl):
            buf = (d1_tr if (step // 7) % 2 == 0 else d2_tr) if step % 7 == 0 else d3_tr
            x, y = get_batch(buf, bs, sl, device)
            _, loss = m(x, y); om.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); om.step()
        f1, f2, f3 = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        tx19_runs["Transformer-1.9M + Replay (15%)"].append({"p1": p1, "f1": f1, "delta": f1-p1, "rel": (f1-p1)/p1, "f2": f2, "f3": f3, "avg": (f1+f2+f3)/3})
        print(f"TX-1.9M seed {s} done in {time.perf_counter()-t0:.1f}s (P1={p1:.2f})", flush=True)

    tx19_summary = {}
    for k, runs in tx19_runs.items():
        tx19_summary[k] = {m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs], ddof=1))} for m in runs[0]}
        d = tx19_summary[k]
        print(f"  {k:32s}: P1={d['p1']['mean']:.2f}±{d['p1']['std']:.2f}, Shk={d['f1']['mean']:.2f}±{d['f1']['std']:.2f} (+{d['delta']['mean']:.2f}, {d['rel']['mean']*100:.1f}%), Py={d['f2']['mean']:.2f}, JSON={d['f3']['mean']:.2f}, Avg={d['avg']['mean']:.2f}±{d['avg']['std']:.2f}")

    # 2. Matched-P1 Transformer (865k, 360 steps) + Replay (15%) on Seed 42
    torch.manual_seed(42)
    m_tx = TransformerBaseline(vocab_size, dim=128, n_layers=4).to(device)
    om = torch.optim.AdamW(m_tx.parameters(), lr=3e-3, weight_decay=0.01)
    train_steps(m_tx, om, d1_tr, 360, bs, sl, device)
    p1_m = eval_ppl(m_tx, d1_te, bs, sl, device)
    om_cl = torch.optim.AdamW(m_tx.parameters(), lr=2e-3, weight_decay=0.01)
    m_tx.train()
    for step in range(steps_cl):
        x, y = get_batch(d1_tr if step % 7 == 0 else d2_tr, bs, sl, device)
        _, loss = m_tx(x, y); om_cl.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m_tx.parameters(), 1.0); om_cl.step()
    m_tx.train()
    for step in range(steps_cl):
        buf = (d1_tr if (step // 7) % 2 == 0 else d2_tr) if step % 7 == 0 else d3_tr
        x, y = get_batch(buf, bs, sl, device)
        _, loss = m_tx(x, y); om_cl.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m_tx.parameters(), 1.0); om_cl.step()
    f1, f2, f3 = eval_ppl(m_tx, d1_te, bs, sl, device), eval_ppl(m_tx, d2_te, bs, sl, device), eval_ppl(m_tx, d3_te, bs, sl, device)
    matched_p1 = {"p1": p1_m, "f1": f1, "delta": f1-p1_m, "rel": (f1-p1_m)/p1_m, "f2": f2, "f3": f3, "avg": (f1+f2+f3)/3}
    print(f"Matched-P1 TX+Replay (360 P1 steps): P1={p1_m:.2f}, Shk={f1:.2f} (+{f1-p1_m:.2f}, {(f1-p1_m)/p1_m*100:.1f}%), Py={f2:.2f}, JSON={f3:.2f}, Avg={(f1+f2+f3)/3:.2f}")

    # 3. EWC lambda sweep (100, 400, 1000) on Seed 42
    torch.manual_seed(42)
    base865 = TransformerBaseline(vocab_size, dim=128, n_layers=4).to(device)
    o8 = torch.optim.AdamW(base865.parameters(), lr=3e-3, weight_decay=0.01)
    train_steps(base865, o8, d1_tr, steps_p1, bs, sl, device)
    p1_8 = eval_ppl(base865, d1_te, bs, sl, device)
    ewc_sweep = {}
    for lam in [100.0, 400.0, 1000.0]:
        m = copy.deepcopy(base865)
        om = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
        anc = [({n: p.detach().clone() for n, p in m.named_parameters()}, compute_fisher(m, d1_tr, bs, sl, device, samples=6))]
        train_steps(m, om, d2_tr, steps_cl, bs, sl, device, anchors=anc, lam=lam)
        anc.append(({n: p.detach().clone() for n, p in m.named_parameters()}, compute_fisher(m, d2_tr, bs, sl, device, samples=6)))
        train_steps(m, om, d3_tr, steps_cl, bs, sl, device, anchors=anc, lam=lam)
        f1, f2, f3 = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        ewc_sweep[str(int(lam))] = {"p1": p1_8, "f1": f1, "delta": f1-p1_8, "f2": f2, "f3": f3, "avg": (f1+f2+f3)/3}
        print(f"EWC lam={int(lam):4d}: Shk={f1:.2f} (+{f1-p1_8:.2f}), Py={f2:.2f}, JSON={f3:.2f}, Avg={(f1+f2+f3)/3:.2f}")

    with open(INTER_DIR / "vuln_part1.json", "w") as f:
        json.dump({"tx19_summary": tx19_summary, "matched_p1": matched_p1, "ewc_sweep": ewc_sweep}, f, indent=2)


def train_simple_bpe(texts: list[str], num_merges: int = 400):
    """Fast character-pair BPE over real corpora."""
    # Start from byte/char tokens
    all_text = "\n".join(texts)[:180000]
    chars = sorted(set(all_text))
    vocab = {c: i for i, c in enumerate(chars)}
    ids = [vocab[c] for c in all_text]
    merges = {}
    next_id = len(vocab)
    for _ in range(num_merges):
        pairs = Counter(zip(ids, ids[1:]))
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        merges[best] = next_id
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i+1]) == best:
                new_ids.append(next_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        ids = new_ids
        next_id += 1

    def encode(s: str) -> torch.Tensor:
        seq = [vocab.get(c, 0) for c in s]
        for pair, nid in merges.items():
            new_seq = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i+1]) == pair:
                    new_seq.append(nid)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            seq = new_seq
        return torch.tensor(seq, dtype=torch.long)

    return encode, next_id


def run_part2(d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size):
    device = torch.device("cpu")
    bs, sl, steps_p1, steps_cl = 16, 64, 160, 80

    # 1. ModernMSSN with post-AdamW plasticity masking across 3 seeds
    mssn_runs = []
    for s in [42, 123, 777]:
        t0 = time.perf_counter()
        torch.manual_seed(s)
        m = ModernMSSN(vocab_size, dim=128, n_layers=4, state_dim=8).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        train_steps(m, opt, d1_tr, steps_p1, bs, sl, device)
        p1 = eval_ppl(m, d1_te, bs, sl, device)

        cl_params = [mod.values for mod in m.get_metaplastic_modules()]
        opt_cl = torch.optim.AdamW(cl_params, lr=1.5e-1, weight_decay=0.0)
        m.lock_all_columns(boost=5.0)
        m.train()
        for _ in range(steps_cl):
            x, y = get_batch(d2_tr, bs, sl, device)
            m.continual_adapt_batch(x, y, opt_cl)
        p2_shk = eval_ppl(m, d1_te, bs, sl, device)

        m.lock_all_columns(boost=5.0)
        m.train()
        for _ in range(steps_cl):
            x, y = get_batch(d3_tr, bs, sl, device)
            m.continual_adapt_batch(x, y, opt_cl)
        f1, f2, f3 = eval_ppl(m, d1_te, bs, sl, device), eval_ppl(m, d2_te, bs, sl, device), eval_ppl(m, d3_te, bs, sl, device)
        mssn_runs.append({"p1": p1, "p2_shk": p2_shk, "f1": f1, "delta": f1-p1, "rel": (f1-p1)/p1, "f2": f2, "f3": f3, "avg": (f1+f2+f3)/3})
        print(f"ModernMSSN (post-AdamW) seed {s} ({time.perf_counter()-t0:.1f}s): P1={p1:.2f}, Shk={f1:.2f} (+{f1-p1:.2f}), Py={f2:.2f}, JSON={f3:.2f}, Avg={(f1+f2+f3)/3:.2f}", flush=True)

    mssn_summary = {k: {"mean": float(np.mean([r[k] for r in mssn_runs])), "std": float(np.std([r[k] for r in mssn_runs], ddof=1))} for k in mssn_runs[0]}

    # 2. Transformer + Replay (15%) on Scrambled Vocab (Table 5 baseline)
    torch.manual_seed(42)
    g1 = torch.Generator().manual_seed(101); perm_py = torch.randperm(vocab_size, generator=g1)
    g2 = torch.Generator().manual_seed(202); perm_js = torch.randperm(vocab_size, generator=g2)
    sd2_tr, sd2_te = perm_py[d2_tr], perm_py[d2_te]
    sd3_tr, sd3_te = perm_js[d3_tr], perm_js[d3_te]

    tx_s = TransformerBaseline(vocab_size, dim=128, n_layers=4).to(device)
    o_s = torch.optim.AdamW(tx_s.parameters(), lr=3e-3, weight_decay=0.01)
    train_steps(tx_s, o_s, d1_tr, steps_p1, bs, sl, device)
    p1_s = eval_ppl(tx_s, d1_te, bs, sl, device)
    o_cl = torch.optim.AdamW(tx_s.parameters(), lr=2e-3, weight_decay=0.01)
    tx_s.train()
    for step in range(steps_cl):
        x, y = get_batch(d1_tr if step % 7 == 0 else sd2_tr, bs, sl, device)
        _, loss = tx_s(x, y); o_cl.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(tx_s.parameters(), 1.0); o_cl.step()
    tx_s.train()
    for step in range(steps_cl):
        buf = (d1_tr if (step // 7) % 2 == 0 else sd2_tr) if step % 7 == 0 else sd3_tr
        x, y = get_batch(buf, bs, sl, device)
        _, loss = tx_s(x, y); o_cl.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(tx_s.parameters(), 1.0); o_cl.step()
    sf1, sf2, sf3 = eval_ppl(tx_s, d1_te, bs, sl, device), eval_ppl(tx_s, sd2_te, bs, sl, device), eval_ppl(tx_s, sd3_te, bs, sl, device)
    scrambled_tx_replay = {"p1": p1_s, "f1": sf1, "delta": sf1-p1_s, "f2": sf2, "f3": sf3}
    print(f"Scrambled TX+Replay (15%): P1={p1_s:.2f}, Shk={sf1:.2f} (+{sf1-p1_s:.2f}), Shifted-Py={sf2:.2f}, Shifted-JSON={sf3:.2f}")

    # 3. PyTorch BPE Subword Validation (~480 tokens)
    shk_txt = (INTER_DIR / "tinyshakespeare.txt").read_text(encoding="utf-8")[:100000]
    import difflib
    py_txt = Path(difflib.__file__).read_text(encoding="utf-8")[:60000]
    js_recs = [json.dumps({"pkg": f"mod-{i}", "ver": f"1.{i%10}.0", "deps": [f"dep-{i%5}"], "ok": i % 2 == 0}) for i in range(900)]
    js_txt = "\n".join(js_recs)[:60000]

    encode, bpe_vocab = train_simple_bpe([shk_txt, py_txt, js_txt], num_merges=400)
    b1 = encode(shk_txt); b2 = encode(py_txt); b3 = encode(js_txt)
    b1_tr, b1_te = b1[:int(0.85*len(b1))], b1[int(0.85*len(b1)):]
    b2_tr, b2_te = b2[:int(0.85*len(b2))], b2[int(0.85*len(b2)):]
    b3_tr, b3_te = b3[:int(0.85*len(b3))], b3[int(0.85*len(b3)):]

    # TX+Replay on BPE
    torch.manual_seed(42)
    b_tx = TransformerBaseline(bpe_vocab, dim=128, n_layers=4).to(device)
    o_bt = torch.optim.AdamW(b_tx.parameters(), lr=3e-3, weight_decay=0.01)
    train_steps(b_tx, o_bt, b1_tr, 120, bs, sl, device)
    bp1_tx = eval_ppl(b_tx, b1_te, bs, sl, device)
    o_btc = torch.optim.AdamW(b_tx.parameters(), lr=2e-3, weight_decay=0.01)
    b_tx.train()
    for step in range(60):
        x, y = get_batch(b1_tr if step % 7 == 0 else b2_tr, bs, sl, device)
        _, loss = b_tx(x, y); o_btc.zero_grad(set_to_none=True); loss.backward(); o_btc.step()
    b_tx.train()
    for step in range(60):
        buf = (b1_tr if (step // 7) % 2 == 0 else b2_tr) if step % 7 == 0 else b3_tr
        x, y = get_batch(buf, bs, sl, device)
        _, loss = b_tx(x, y); o_btc.zero_grad(set_to_none=True); loss.backward(); o_btc.step()
    bt1, bt2, bt3 = eval_ppl(b_tx, b1_te, bs, sl, device), eval_ppl(b_tx, b2_te, bs, sl, device), eval_ppl(b_tx, b3_te, bs, sl, device)

    # ModernMSSN on BPE
    torch.manual_seed(42)
    b_ms = ModernMSSN(bpe_vocab, dim=128, n_layers=4, state_dim=8).to(device)
    o_bm = torch.optim.AdamW(b_ms.parameters(), lr=3e-3, weight_decay=0.01)
    train_steps(b_ms, o_bm, b1_tr, 120, bs, sl, device)
    bp1_ms = eval_ppl(b_ms, b1_te, bs, sl, device)
    cl_p = [mod.values for mod in b_ms.get_metaplastic_modules()]
    o_bmc = torch.optim.AdamW(cl_p, lr=1.5e-1, weight_decay=0.0)
    b_ms.lock_all_columns(boost=5.0)
    b_ms.train()
    for _ in range(60):
        x, y = get_batch(b2_tr, bs, sl, device)
        b_ms.continual_adapt_batch(x, y, o_bmc)
    b_ms.lock_all_columns(boost=5.0)
    b_ms.train()
    for _ in range(60):
        x, y = get_batch(b3_tr, bs, sl, device)
        b_ms.continual_adapt_batch(x, y, o_bmc)
    bm1, bm2, bm3 = eval_ppl(b_ms, b1_te, bs, sl, device), eval_ppl(b_ms, b2_te, bs, sl, device), eval_ppl(b_ms, b3_te, bs, sl, device)

    bpe_res = {
        "bpe_vocab": bpe_vocab,
        "tx_replay": {"p1": bp1_tx, "f1": bt1, "delta": bt1-bp1_tx, "f2": bt2, "f3": bt3, "avg": (bt1+bt2+bt3)/3},
        "mssn": {"p1": bp1_ms, "f1": bm1, "delta": bm1-bp1_ms, "f2": bm2, "f3": bm3, "avg": (bm1+bm2+bm3)/3},
    }
    print(f"PyTorch BPE ({bpe_vocab} tokens): TX+Replay P1={bp1_tx:.2f}->Shk={bt1:.2f} (+{bt1-bp1_tx:.2f}), Avg={(bt1+bt2+bt3)/3:.2f} | MSSN P1={bp1_ms:.2f}->Shk={bm1:.2f} (+{bm1-bp1_ms:.2f}), Avg={(bm1+bm2+bm3)/3:.2f}")

    with open(INTER_DIR / "vuln_part2.json", "w") as f:
        json.dump({"mssn_summary": mssn_summary, "scrambled_tx_replay": scrambled_tx_replay, "bpe_res": bpe_res}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["part1", "part2"], required=True)
    args = ap.parse_args()
    d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size = load_real_corpora(INTER_DIR)
    if args.part == "part1":
        run_part1(d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size)
    else:
        run_part2(d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size)

if __name__ == "__main__":
    main()
