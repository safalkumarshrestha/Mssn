"""
mssn_sota_cl_baselines.py — ModernMSSN vs. SOTA Continual Learning Baselines
===========================================================================
Compares ModernMSSN (zero replay, no task IDs) head-to-head on CPU against:
  1. Transformer + LoRA (rank=8, sequential adapter adaptation, no task IDs)
  2. Transformer + EWC (Elastic Weight Consolidation with diagonal Fisher)
  3. Transformer + Experience Replay (15% prior-domain replay buffer)

Dataset: TinyShakespeare -> Python difflib.py -> Structured JSON
"""

from __future__ import annotations
import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mssn_modern_llm import (
    ModernMSSN,
    TransformerBaseline,
    eval_ppl,
    get_batch,
    load_real_corpora,
)


# ---------------------------------------------------------------------------
# 1. LoRA Wrapper for TransformerBaseline
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(base.in_features, rank) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(rank, base.out_features))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


def attach_lora(tx: TransformerBaseline, rank: int = 8) -> list[nn.Parameter]:
    for p in tx.parameters():
        p.requires_grad = False
    lora_params = []
    for blk in tx.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank)
        lora_params.extend([
            blk.attn.qkv.lora_A, blk.attn.qkv.lora_B,
            blk.attn.proj.lora_A, blk.attn.proj.lora_B,
        ])
    return lora_params


# ---------------------------------------------------------------------------
# 2. EWC Helper (Diagonal Fisher Information)
# ---------------------------------------------------------------------------
def compute_fisher(model: nn.Module, data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device, samples: int = 12):
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for _ in range(samples):
        x, y = get_batch(data, batch_size, seq_len, device)
        model.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += (p.grad.detach() ** 2) / samples
    return fisher


def ewc_penalty(model: nn.Module, anchors: list[tuple[dict, dict]], lam: float = 400.0) -> torch.Tensor:
    pen = model.embed.weight.new_tensor(0.0)
    for prev_params, fisher in anchors:
        for n, p in model.named_parameters():
            if n in fisher:
                pen = pen + (fisher[n] * (p - prev_params[n]) ** 2).sum()
    return 0.5 * lam * pen


# ---------------------------------------------------------------------------
# 3. Benchmark Runner
# ---------------------------------------------------------------------------
def pretrain_phase1(model: nn.Module, d1_tr, d1_te, args, device) -> tuple[float, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    model.train()
    for _ in range(args.steps):
        x, y = get_batch(d1_tr, args.batch_size, args.seq_len, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    ppl = eval_ppl(model, d1_te, args.batch_size, args.seq_len, device)
    return ppl, dt


def run_all(args):
    torch.manual_seed(42)
    device = torch.device("cpu")
    d1_tr, d1_te, d2_tr, d2_te, d3_tr, d3_te, vocab_size = load_real_corpora(Path(args.data_dir))

    # Pretrain ONE shared Transformer checkpoint for fair Phase-1 parity across TX baselines
    base_tx = TransformerBaseline(vocab_size, dim=args.dim, n_layers=args.layers).to(device)
    tx_p1_ppl, tx_p1_t = pretrain_phase1(base_tx, d1_tr, d1_te, args, device)
    print(f"Shared Transformer Phase 1 (Shakespeare): {tx_p1_ppl:.2f} PPL ({tx_p1_t:.1f}s)")

    results = []

    # --- Baseline 1: Transformer + LoRA ---
    tx_lora = copy.deepcopy(base_tx)
    lora_params = attach_lora(tx_lora, rank=8)
    opt_lora = torch.optim.AdamW(lora_params, lr=3e-3)
    for d_tr in (d2_tr, d3_tr):
        tx_lora.train()
        for _ in range(args.cl_steps):
            x, y = get_batch(d_tr, args.batch_size, args.seq_len, device)
            _, loss = tx_lora(x, y)
            opt_lora.zero_grad(set_to_none=True)
            loss.backward()
            opt_lora.step()
    results.append((
        "Transformer + LoRA (r=8)",
        tx_p1_ppl,
        eval_ppl(tx_lora, d1_te, args.batch_size, args.seq_len, device),
        eval_ppl(tx_lora, d2_te, args.batch_size, args.seq_len, device),
        eval_ppl(tx_lora, d3_te, args.batch_size, args.seq_len, device),
    ))

    # --- Baseline 2: Transformer + EWC ---
    tx_ewc = copy.deepcopy(base_tx)
    opt_ewc = torch.optim.AdamW(tx_ewc.parameters(), lr=2e-3)
    anchors = []
    for d_prev, d_cur in [(d1_tr, d2_tr), (d2_tr, d3_tr)]:
        prev_p = {n: p.detach().clone() for n, p in tx_ewc.named_parameters()}
        fish = compute_fisher(tx_ewc, d_prev, args.batch_size, args.seq_len, device)
        anchors.append((prev_p, fish))
        tx_ewc.train()
        for _ in range(args.cl_steps):
            x, y = get_batch(d_cur, args.batch_size, args.seq_len, device)
            _, loss = tx_ewc(x, y)
            total_loss = loss + ewc_penalty(tx_ewc, anchors, lam=400.0)
            opt_ewc.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(tx_ewc.parameters(), 1.0)
            opt_ewc.step()
    results.append((
        "Transformer + EWC",
        tx_p1_ppl,
        eval_ppl(tx_ewc, d1_te, args.batch_size, args.seq_len, device),
        eval_ppl(tx_ewc, d2_te, args.batch_size, args.seq_len, device),
        eval_ppl(tx_ewc, d3_te, args.batch_size, args.seq_len, device),
    ))

    # --- Baseline 3: Transformer + 15% Experience Replay ---
    tx_rep = copy.deepcopy(base_tx)
    opt_rep = torch.optim.AdamW(tx_rep.parameters(), lr=2e-3)
    replay_pool = [d1_tr]
    for d_cur in (d2_tr, d3_tr):
        tx_rep.train()
        for step in range(args.cl_steps):
            if step % 6 == 0:
                src = replay_pool[step % len(replay_pool)]
            else:
                src = d_cur
            x, y = get_batch(src, args.batch_size, args.seq_len, device)
            _, loss = tx_rep(x, y)
            opt_rep.zero_grad(set_to_none=True)
            loss.backward()
            opt_rep.step()
        replay_pool.append(d_cur)
    results.append((
        "Transformer + Replay (15%)",
        tx_p1_ppl,
        eval_ppl(tx_rep, d1_te, args.batch_size, args.seq_len, device),
        eval_ppl(tx_rep, d2_te, args.batch_size, args.seq_len, device),
        eval_ppl(tx_rep, d3_te, args.batch_size, args.seq_len, device),
    ))

    # --- Ours: ModernMSSN (Zero Replay, No Task IDs) ---
    mssn = ModernMSSN(vocab_size, dim=args.dim, n_layers=args.layers).to(device)
    m_p1_ppl, m_p1_t = pretrain_phase1(mssn, d1_tr, d1_te, args, device)
    print(f"ModernMSSN Phase 1 (Shakespeare):         {m_p1_ppl:.2f} PPL ({m_p1_t:.1f}s)")
    cl_params = [m.values for m in mssn.get_metaplastic_modules()]
    opt_cl = torch.optim.AdamW(cl_params, lr=1.5e-1, weight_decay=0.0)
    for d_cur in (d2_tr, d3_tr):
        mssn.lock_all_columns(boost=5.0)
        for _ in range(args.cl_steps):
            x, y = get_batch(d_cur, args.batch_size, args.seq_len, device)
            mssn.continual_adapt_batch(x, y, opt_cl)
    results.append((
        "ModernMSSN (Zero Replay)",
        m_p1_ppl,
        eval_ppl(mssn, d1_te, args.batch_size, args.seq_len, device),
        eval_ppl(mssn, d2_te, args.batch_size, args.seq_len, device),
        eval_ppl(mssn, d3_te, args.batch_size, args.seq_len, device),
    ))

    print("\n" + "=" * 84)
    print(f"{'Method':<28} | {'P1 Shk':>7} | {'Final Shk (Delta)':>18} | {'Final Py':>8} | {'Final JSON':>10} | {'3-Dom Avg':>9}")
    print("-" * 84)
    for name, p1, f1, f2, f3 in results:
        avg = (f1 + f2 + f3) / 3.0
        print(f"{name:<28} | {p1:>7.2f} | {f1:>6.2f} ({f1-p1:+6.2f})   | {f2:>8.2f} | {f3:>10.2f} | {avg:>9.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="artifacts/file_generation/ttl=63d/intermediate")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--cl_steps", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=64)
    run_all(p.parse_args())
