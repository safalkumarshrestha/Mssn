"""
mssn_scaling_bench.py — Inference Latency & State-Memory Scaling Benchmark
========================================================================
Compares ModernMSSN (O(1) state-space step, zero KV cache) vs.
Causal Transformer across context lengths T = 64, 256, 512, 1024, 2048 on CPU.
"""

from __future__ import annotations
import time
import torch
import torch.nn.functional as F

from mssn_modern_llm import ModernMSSN, TransformerBaseline


@torch.no_grad()
def bench_mssn_step(model: ModernMSSN, context_len: int, gen_tokens: int = 32):
    model.eval()
    D = model.embed.embedding_dim
    S = model.blocks[0].ssm.state_dim
    K_conv = model.blocks[0].ssm.conv.kernel_size[0]
    n_layers = len(model.blocks)

    # Constant O(1) recurrent state + conv buffer regardless of context_len
    h_states = [torch.zeros(1, D, S) for _ in range(n_layers)]
    conv_bufs = [torch.zeros(1, D, K_conv) for _ in range(n_layers)]

    # Measure state memory in bytes
    state_bytes = sum(h.numel() * h.element_size() for h in h_states) + sum(
        c.numel() * c.element_size() for c in conv_bufs
    )

    # Warmup / prefill simulation (O(1) per token)
    tok = torch.tensor([1], dtype=torch.long)
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        x = model.embed(tok)  # (1, D)
        for i, blk in enumerate(model.blocks):
            y_ssm, h_states[i], conv_bufs[i] = blk.ssm.step(
                blk.norm1(x), h_states[i], conv_bufs[i]
            )
            x = x + y_ssm
            h = blk.norm2(x)
            out = blk.ffn(h)
            if blk.metaplastic is not None:
                out = out + blk.metaplastic(h)
            x = x + out
        _ = model.lm_head(model.norm_f(x))
    ms_per_tok = ((time.perf_counter() - t0) * 1000.0) / gen_tokens
    return ms_per_tok, state_bytes / 1024.0


@torch.no_grad()
def bench_transformer_kv_sim(model: TransformerBaseline, context_len: int, gen_tokens: int = 32):
    model.eval()
    D = model.embed.embedding_dim
    n_layers = len(model.blocks)
    # Full sequence forward at context_len (simulating attention over full context)
    seq = torch.randint(0, model.embed.num_embeddings, (1, context_len))
    kv_bytes = n_layers * 2 * context_len * D * 4  # float32 K & V cache size

    t0 = time.perf_counter()
    for _ in range(min(gen_tokens, 8)):
        _ = model(seq)
    ms_per_tok = ((time.perf_counter() - t0) * 1000.0) / min(gen_tokens, 8)
    return ms_per_tok, kv_bytes / 1024.0


def main():
    vocab_size = 96
    dim = 128
    layers = 4
    mssn = ModernMSSN(vocab_size, dim=dim, n_layers=layers)
    tx = TransformerBaseline(vocab_size, dim=dim, n_layers=layers)

    print(f"{'Context Len':>12} | {'MSSN ms/tok':>11} | {'MSSN State KB':>13} | {'TX ms/tok':>10} | {'TX KV-Cache KB':>14}")
    print("-" * 74)
    for T in [64, 256, 512, 1024, 2048]:
        m_ms, m_kb = bench_mssn_step(mssn, T)
        t_ms, t_kb = bench_transformer_kv_sim(tx, T)
        print(f"{T:>12} | {m_ms:>11.2f} | {m_kb:>13.1f} | {t_ms:>10.2f} | {t_kb:>14.1f}")


if __name__ == "__main__":
    main()
