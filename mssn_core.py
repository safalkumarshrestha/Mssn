"""
mssn_core.py — Metaplastic Sparse State Network (MSSN)
=======================================================
Reusable, non-Transformer continual-learning sequence architecture featuring:
- O(1) per-step multi-timescale state-space encoder (no attention, no KV cache)
- Causal-ablation selective write gates (g_tok in [0.01, 1.0])
- Sparse top-k dendritic/associative columns with metaplastic locking
- Stability-protected column consolidation under strict memory budgets
- Checkpoint save/load (.npz) and autoregressive generation
"""

from __future__ import annotations
from pathlib import Path
import numpy as np


class MetaplasticSparseNet:
    """Non-Transformer continual-learning sequence model."""

    def __init__(
        self,
        vocab_size: int,
        state_dim: int = 64,
        max_columns: int = 512,
        top_k: int = 4,
        novelty_threshold: float = 0.88,
        use_selective_gate: bool = True,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.state_dim = state_dim
        self.max_columns = max_columns
        self.top_k = top_k
        self.novelty_threshold = novelty_threshold
        self.use_selective_gate = use_selective_gate

        self.E = rng.normal(0, 1.0 / np.sqrt(state_dim), (vocab_size, state_dim))
        Q, _ = np.linalg.qr(rng.normal(0, 1.0, (state_dim, state_dim)))
        self.A_fast = Q * 0.48
        self.A_slow = Q * 0.90

        self.gate = np.full(vocab_size, 0.75 if use_selective_gate else 1.0)
        self.gate_lock = np.zeros(vocab_size)

        self.keys = np.zeros((max_columns, state_dim * 2))
        self.values = np.zeros((max_columns, vocab_size))
        self.stability = np.zeros(max_columns)
        self.n_active = 0
        self.merges = 0

    def param_count(self) -> int:
        return (
            self.E.size
            + self.A_fast.size
            + self.gate.size
            + self.n_active * (self.keys.shape[1] + self.vocab_size)
        )

    def active_params_per_step(self) -> int:
        return self.state_dim * 2 + self.top_k * (self.keys.shape[1] + self.vocab_size)

    def init_state(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(self.state_dim), np.zeros(self.state_dim)

    def step_state(
        self,
        s_fast: np.ndarray,
        s_slow: np.ndarray,
        tok: int,
        override_g: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        g = float(self.gate[tok]) if override_g is None else override_g
        x = self.E[tok]
        if self.use_selective_gate:
            s_fast_next = (1.0 - g) * s_fast + g * np.tanh(s_fast @ self.A_fast + x)
            s_slow_next = (1.0 - g) * s_slow + g * np.tanh(s_slow @ self.A_slow + 0.55 * x)
        else:
            s_fast_next = np.tanh(s_fast @ self.A_fast + x)
            s_slow_next = np.tanh(s_slow @ self.A_slow + 0.55 * x)
        return s_fast_next, s_slow_next

    def encode_sequence(self, seq: list[int], mask_tok: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        s_fast, s_slow = self.init_state()
        for tok in seq:
            g_ov = 0.0 if (mask_tok is not None and tok == mask_tok) else None
            s_fast, s_slow = self.step_state(s_fast, s_slow, tok, override_g=g_ov)
        return s_fast, s_slow

    @staticmethod
    def norm_state(s_fast: np.ndarray, s_slow: np.ndarray) -> np.ndarray:
        s = np.concatenate([s_fast, s_slow])
        return s / (np.linalg.norm(s) + 1e-8)

    def predict_from_state(self, state: np.ndarray):
        if self.n_active == 0:
            probs = np.full(self.vocab_size, 1.0 / self.vocab_size)
            return probs, np.array([], dtype=int), np.array([]), 0.0
        sims = self.keys[: self.n_active] @ state
        max_sim = float(sims.max())
        k = min(self.top_k, self.n_active)
        idx = np.argpartition(sims, -k)[-k:]
        top_sims = sims[idx]
        exp_s = np.exp((top_sims - top_sims.max()) * 16.0)
        weights = exp_s / (exp_s.sum() + 1e-8)
        logits = weights @ self.values[idx]
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return probs, idx, weights, max_sim

    def _consolidate_least_stable_pair(self):
        n = self.n_active
        K = self.keys[:n]
        sim_mat = K @ K.T
        stab = self.stability[:n]
        score = sim_mat - 0.08 * (stab[:, None] + stab[None, :])
        np.fill_diagonal(score, -1e9)
        i, j = divmod(int(np.argmax(score)), n)
        if i > j:
            i, j = j, i
        wi, wj = stab[i] + 1e-6, stab[j] + 1e-6
        merged_k = (wi * self.keys[i] + wj * self.keys[j]) / (wi + wj)
        self.keys[i] = merged_k / (np.linalg.norm(merged_k) + 1e-8)
        self.values[i] = (wi * self.values[i] + wj * self.values[j]) / (wi + wj)
        self.stability[i] = wi + wj
        last = n - 1
        if j != last:
            self.keys[j] = self.keys[last]
            self.values[j] = self.values[last]
            self.stability[j] = self.stability[last]
        self.n_active -= 1
        self.merges += 1

    def update_step(self, state: np.ndarray, target: int, lr: float = 0.65):
        probs, idx, weights, max_sim = self.predict_from_state(state)
        pred = int(np.argmax(probs))
        surprise = 1.0 - float(probs[target])

        if max_sim < self.novelty_threshold or (pred != target and max_sim < 0.985):
            if self.n_active >= self.max_columns:
                self._consolidate_least_stable_pair()
            col = self.n_active
            self.keys[col] = state
            self.values[col].fill(0.0)
            self.values[col, target] = 4.5
            self.stability[col] = 1.0
            self.n_active += 1
        elif len(idx) > 0:
            if pred == target:
                best_c = idx[int(np.argmax(weights))]
                self.stability[best_c] += 0.45
            if surprise > 0.02:
                err = np.zeros(self.vocab_size)
                err[target] = 1.0
                err -= probs
                for c, w in zip(idx, weights):
                    plasticity = 1.0 / (1.0 + 0.85 * self.stability[c])
                    self.values[c] += lr * plasticity * w * err

    def train_sequence(self, prompt: list[int], target_seq: list[int], lr: float = 0.65):
        s_fast, s_slow = self.encode_sequence(prompt)
        cur_fast, cur_slow = s_fast.copy(), s_slow.copy()
        for tgt in target_seq:
            state = self.norm_state(cur_fast, cur_slow)
            self.update_step(state, tgt, lr=lr)
            cur_fast, cur_slow = self.step_state(cur_fast, cur_slow, tgt)

        if self.use_selective_gate and target_seq:
            first_tgt = target_seq[0]
            base_probs, *_ = self.predict_from_state(self.norm_state(s_fast, s_slow))
            p_with = float(base_probs[first_tgt])
            for tok in set(prompt[1:]):
                mf, ms = self.encode_sequence(prompt, mask_tok=tok)
                m_probs, *_ = self.predict_from_state(self.norm_state(mf, ms))
                causal_utility = p_with - float(m_probs[first_tgt])
                plasticity = 1.0 / (1.0 + 0.3 * self.gate_lock[tok])
                if causal_utility > 0.05:
                    self.gate[tok] = float(np.clip(self.gate[tok] + 0.12 * plasticity, 0.01, 1.0))
                    self.gate_lock[tok] += 0.4
                elif causal_utility <= 0.01 and self.gate_lock[tok] < 2.0:
                    self.gate[tok] = float(np.clip(self.gate[tok] - 0.10 * plasticity, 0.01, 1.0))

    def generate(self, prompt: list[int], max_len: int, eos_id: int | None = None) -> list[int]:
        s_fast, s_slow = self.encode_sequence(prompt)
        out = []
        for _ in range(max_len):
            state = self.norm_state(s_fast, s_slow)
            probs, *_ = self.predict_from_state(state)
            pred = int(np.argmax(probs))
            out.append(pred)
            if eos_id is not None and pred == eos_id:
                break
            s_fast, s_slow = self.step_state(s_fast, s_slow, pred)
        return out

    def save(self, path: str | Path):
        np.savez_compressed(
            path,
            meta=np.array([
                self.vocab_size,
                self.state_dim,
                self.max_columns,
                self.top_k,
                int(self.use_selective_gate),
                self.n_active,
                self.merges,
            ]),
            novelty_threshold=np.array([self.novelty_threshold]),
            E=self.E,
            A_fast=self.A_fast,
            A_slow=self.A_slow,
            gate=self.gate,
            gate_lock=self.gate_lock,
            keys=self.keys[: self.n_active],
            values=self.values[: self.n_active],
            stability=self.stability[: self.n_active],
        )

    @classmethod
    def load(cls, path: str | Path) -> "MetaplasticSparseNet":
        data = np.load(path)
        vocab_size, state_dim, max_columns, top_k, use_gate, n_active, merges = [
            int(v) for v in data["meta"]
        ]
        model = cls(
            vocab_size=vocab_size,
            state_dim=state_dim,
            max_columns=max_columns,
            top_k=top_k,
            novelty_threshold=float(data["novelty_threshold"][0]),
            use_selective_gate=bool(use_gate),
        )
        model.E = data["E"]
        model.A_fast = data["A_fast"]
        model.A_slow = data["A_slow"]
        model.gate = data["gate"]
        model.gate_lock = data["gate_lock"]
        model.n_active = n_active
        model.merges = merges
        model.keys[:n_active] = data["keys"]
        model.values[:n_active] = data["values"]
        model.stability[:n_active] = data["stability"]
        return model
