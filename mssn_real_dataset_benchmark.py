"""
mssn_real_dataset_benchmark.py — Real-World Dataset Continual Learning Benchmark
===============================================================================
Trains and evaluates MSSN vs. Dense RNN CharLM sequentially on two real datasets:
  1. TinyShakespeare (English literature, held-out test split)
  2. Python 3.11 Standard Library (difflib.py, real source code, held-out test split)

Measures held-out next-character accuracy, Bits-Per-Character (BPC),
catastrophic forgetting, active parameters/step, and text generation.
"""

from __future__ import annotations
import difflib
import time
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# 1. Load Real Datasets & Build Shared Character Vocabulary
# ---------------------------------------------------------------------------
def load_datasets(
    shakespeare_path: str | Path,
    d1_train_chars: int = 12000,
    d1_test_chars: int = 2500,
    d2_train_chars: int = 12000,
    d2_test_chars: int = 2500,
):
    text_d1 = Path(shakespeare_path).read_text(encoding="utf-8")
    text_d2 = Path(difflib.__file__).read_text(encoding="utf-8")

    d1_tr_str = text_d1[:d1_train_chars]
    d1_te_str = text_d1[d1_train_chars : d1_train_chars + d1_test_chars]
    d2_tr_str = text_d2[:d2_train_chars]
    d2_te_str = text_d2[d2_train_chars : d2_train_chars + d2_test_chars]

    chars = sorted(set(d1_tr_str + d1_te_str + d2_tr_str + d2_te_str))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for i, c in enumerate(chars)}

    def enc(s: str) -> np.ndarray:
        return np.array([c2i[c] for c in s], dtype=np.int32)

    return (
        enc(d1_tr_str),
        enc(d1_te_str),
        enc(d2_tr_str),
        enc(d2_te_str),
        c2i,
        i2c,
    )


# ---------------------------------------------------------------------------
# 2. Baseline: Dense RNN Character Language Model (SGD)
# ---------------------------------------------------------------------------
class DenseRNNCharLM:
    def __init__(self, vocab_size: int, hidden_dim: int = 96, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        self.E = rng.normal(0, 0.12, (vocab_size, hidden_dim))
        self.W_h = rng.normal(0, 0.08, (hidden_dim, hidden_dim))
        self.W_out = rng.normal(0, 0.06, (hidden_dim, vocab_size))
        self.b_out = np.zeros(vocab_size)

    def param_count(self) -> int:
        return self.E.size + self.W_h.size + self.W_out.size + self.b_out.size

    def train_stream(self, tokens: np.ndarray, lr: float = 0.03):
        h = np.zeros(self.hidden_dim)
        for t in range(len(tokens) - 1):
            x_tok, tgt = int(tokens[t]), int(tokens[t + 1])
            h_prev = h
            h = np.tanh(self.E[x_tok] + h_prev @ self.W_h)
            logits = h @ self.W_out + self.b_out
            logits -= logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()

            dlogits = probs
            dlogits[tgt] -= 1.0
            self.W_out -= lr * np.outer(h, dlogits)
            self.b_out -= lr * dlogits
            dh = dlogits @ self.W_out.T
            dtanh = dh * (1.0 - h ** 2)
            self.W_h -= lr * np.outer(h_prev, dtanh)
            self.E[x_tok] -= lr * dtanh

    def eval_stream(self, tokens: np.ndarray):
        h = np.zeros(self.hidden_dim)
        correct = 0
        nll = 0.0
        total = len(tokens) - 1
        for t in range(total):
            x_tok, tgt = int(tokens[t]), int(tokens[t + 1])
            h = np.tanh(self.E[x_tok] + h @ self.W_h)
            logits = h @ self.W_out + self.b_out
            logits -= logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()
            if int(np.argmax(probs)) == tgt:
                correct += 1
            nll -= float(np.log(probs[tgt] + 1e-12))
        return 100.0 * correct / total, (nll / total) / np.log(2.0)

    def generate(self, prefix: str, c2i: dict, i2c: dict, length: int = 80) -> str:
        h = np.zeros(self.hidden_dim)
        for c in prefix[:-1]:
            h = np.tanh(self.E[c2i[c]] + h @ self.W_h)
        cur = c2i[prefix[-1]]
        out = [prefix]
        for _ in range(length):
            h = np.tanh(self.E[cur] + h @ self.W_h)
            logits = h @ self.W_out + self.b_out
            cur = int(np.argmax(logits))
            out.append(i2c[cur])
        return "".join(out)


# ---------------------------------------------------------------------------
# 3. MSSN: Fast Real-Dataset Metaplastic Sparse State Network
# ---------------------------------------------------------------------------
class MetaplasticSparseRealLM:
    def __init__(
        self,
        vocab_size: int,
        state_dim: int = 64,
        max_columns: int = 1200,
        top_k: int = 8,
        novelty_threshold: float = 0.80,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.state_dim = state_dim
        self.max_columns = max_columns
        self.top_k = top_k
        self.novelty_threshold = novelty_threshold

        self.E = rng.normal(0, 1.0 / np.sqrt(state_dim), (vocab_size, state_dim))
        Q, _ = np.linalg.qr(rng.normal(0, 1.0, (state_dim, state_dim)))
        self.A_fast = Q * 0.42
        self.A_slow = Q * 0.85

        self.keys = np.zeros((max_columns, state_dim * 2))
        self.values = np.zeros((max_columns, vocab_size))
        self.stability = np.zeros(max_columns)
        self.n_active = 0
        self.merges = 0

    def param_count(self) -> int:
        return self.E.size + self.A_fast.size + self.n_active * (self.keys.shape[1] + self.vocab_size)

    def active_params_per_step(self) -> int:
        return self.state_dim * 2 + self.top_k * (self.keys.shape[1] + self.vocab_size)

    def _step_state(self, s_fast: np.ndarray, s_slow: np.ndarray, tok: int):
        x = self.E[tok]
        s_fast = np.tanh(s_fast @ self.A_fast + x)
        s_slow = np.tanh(s_slow @ self.A_slow + 0.45 * x)
        return s_fast, s_slow

    @staticmethod
    def _norm_state(s_fast: np.ndarray, s_slow: np.ndarray) -> np.ndarray:
        s = np.concatenate([s_fast, s_slow])
        return s / (np.linalg.norm(s) + 1e-8)

    def _predict(self, state: np.ndarray):
        if self.n_active == 0:
            return np.full(self.vocab_size, 1.0 / self.vocab_size), np.array([], dtype=int), np.array([]), 0.0
        sims = self.keys[: self.n_active] @ state
        max_sim = float(sims.max())
        k = min(self.top_k, self.n_active)
        idx = np.argpartition(sims, -k)[-k:]
        top_sims = sims[idx]
        exp_s = np.exp((top_sims - top_sims.max()) * 14.0)
        weights = exp_s / (exp_s.sum() + 1e-8)
        logits = weights @ self.values[idx]
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return probs, idx, weights, max_sim

    def _consolidate_least_stable_pair(self):
        n = self.n_active
        # Subsample 96 candidate columns for O(1)-bounded consolidation speed
        cand = np.argpartition(self.stability[:n], min(96, n - 1))[: min(96, n)]
        K = self.keys[cand]
        sim_mat = K @ K.T
        stab = self.stability[cand]
        score = sim_mat - 0.06 * (stab[:, None] + stab[None, :])
        np.fill_diagonal(score, -1e9)
        ci, cj = divmod(int(np.argmax(score)), len(cand))
        i, j = int(cand[ci]), int(cand[cj])
        if i > j:
            i, j = j, i
        wi, wj = self.stability[i] + 1e-6, self.stability[j] + 1e-6
        mk = (wi * self.keys[i] + wj * self.keys[j]) / (wi + wj)
        self.keys[i] = mk / (np.linalg.norm(mk) + 1e-8)
        self.values[i] = (wi * self.values[i] + wj * self.values[j]) / (wi + wj)
        self.stability[i] = wi + wj
        last = n - 1
        if j != last:
            self.keys[j] = self.keys[last]
            self.values[j] = self.values[last]
            self.stability[j] = self.stability[last]
        self.n_active -= 1
        self.merges += 1

    def train_stream(self, tokens: np.ndarray, lr: float = 0.55):
        s_fast = np.zeros(self.state_dim)
        s_slow = np.zeros(self.state_dim)
        for t in range(len(tokens) - 1):
            x_tok, tgt = int(tokens[t]), int(tokens[t + 1])
            s_fast, s_slow = self._step_state(s_fast, s_slow, x_tok)
            state = self._norm_state(s_fast, s_slow)
            probs, idx, weights, max_sim = self._predict(state)
            pred = int(np.argmax(probs))
            surprise = 1.0 - float(probs[tgt])

            if max_sim < self.novelty_threshold:
                if self.n_active >= self.max_columns:
                    self._consolidate_least_stable_pair()
                col = self.n_active
                self.keys[col] = state
                self.values[col].fill(0.0)
                self.values[col, tgt] = 2.5
                self.stability[col] = 1.0
                self.n_active += 1
            elif len(idx) > 0:
                if pred == tgt:
                    best_c = idx[int(np.argmax(weights))]
                    self.stability[best_c] += 0.35
                if surprise > 0.05:
                    err = np.zeros(self.vocab_size)
                    err[tgt] = 1.0
                    err -= probs
                    for c, w in zip(idx, weights):
                        plasticity = 1.0 / (1.0 + 0.8 * self.stability[c])
                        self.values[c] += lr * plasticity * w * err

    def eval_stream(self, tokens: np.ndarray):
        s_fast = np.zeros(self.state_dim)
        s_slow = np.zeros(self.state_dim)
        correct = 0
        nll = 0.0
        total = len(tokens) - 1
        for t in range(total):
            x_tok, tgt = int(tokens[t]), int(tokens[t + 1])
            s_fast, s_slow = self._step_state(s_fast, s_slow, x_tok)
            state = self._norm_state(s_fast, s_slow)
            probs, *_ = self._predict(state)
            if int(np.argmax(probs)) == tgt:
                correct += 1
            nll -= float(np.log(probs[tgt] + 1e-12))
        return 100.0 * correct / total, (nll / total) / np.log(2.0)

    def generate(self, prefix: str, c2i: dict, i2c: dict, length: int = 80) -> str:
        s_fast = np.zeros(self.state_dim)
        s_slow = np.zeros(self.state_dim)
        for c in prefix:
            s_fast, s_slow = self._step_state(s_fast, s_slow, c2i[c])
        out = [prefix]
        for _ in range(length):
            state = self._norm_state(s_fast, s_slow)
            probs, *_ = self._predict(state)
            nxt = int(np.argmax(probs))
            out.append(i2c[nxt])
            s_fast, s_slow = self._step_state(s_fast, s_slow, nxt)
        return "".join(out)


# ---------------------------------------------------------------------------
# 4. Run Real-Dataset Sequential Training & Evaluation
# ---------------------------------------------------------------------------
def main():
    shakespeare_path = Path("artifacts/file_generation/ttl=63d/intermediate/tinyshakespeare.txt")
    d1_tr, d1_te, d2_tr, d2_te, c2i, i2c = load_datasets(shakespeare_path)
    vocab_size = len(c2i)

    print(
        f"Datasets: TinyShakespeare (12k train / 2.5k held-out test) -> "
        f"Python stdlib difflib.py (12k train / 2.5k held-out test)"
    )
    print(f"Shared Vocab Size: {vocab_size} chars")
    print("-" * 78)

    baseline = DenseRNNCharLM(vocab_size, hidden_dim=96)
    mssn = MetaplasticSparseRealLM(vocab_size, state_dim=64, max_columns=1200, top_k=8)

    for name, model, epochs in [
        ("Dense RNN CharLM (SGD)", baseline, 2),
        ("Metaplastic Sparse LM (MSSN)", mssn, 2),
    ]:
        t0 = time.perf_counter()
        print(f"\n>>> Training: {name}")
        for _ in range(epochs):
            model.train_stream(d1_tr)
        d1_acc_1, d1_bpc_1 = model.eval_stream(d1_te)
        d2_acc_1, d2_bpc_1 = model.eval_stream(d2_te)
        print(
            f"  After TinyShakespeare | "
            f"Shakespeare Test: {d1_acc_1:5.1f}% ({d1_bpc_1:.2f} bpc) | "
            f"Python Test: {d2_acc_1:5.1f}% ({d2_bpc_1:.2f} bpc)"
        )

        for _ in range(epochs):
            model.train_stream(d2_tr)
        d1_acc_2, d1_bpc_2 = model.eval_stream(d1_te)
        d2_acc_2, d2_bpc_2 = model.eval_stream(d2_te)
        print(
            f"  After Python Stdlib   | "
            f"Shakespeare Test: {d1_acc_2:5.1f}% ({d1_bpc_2:.2f} bpc) | "
            f"Python Test: {d2_acc_2:5.1f}% ({d2_bpc_2:.2f} bpc)"
        )

        elapsed = time.perf_counter() - t0
        forgetting = d1_acc_1 - d1_acc_2
        print(
            f"  Time: {elapsed:.2f}s | Held-Out Avg Acc: {0.5*(d1_acc_2+d2_acc_2):.1f}% | "
            f"Shakespeare Forgetting: {forgetting:+.1f}%"
        )
        if isinstance(model, MetaplasticSparseRealLM):
            print(
                f"  Columns: {model.n_active}/{model.max_columns} (Merges: {model.merges}) | "
                f"Total Params: {model.param_count():,} | Active/Step: {model.active_params_per_step():,}"
            )
        else:
            print(f"  Total Params: {model.param_count():,} (100% active/step)")

        print("  Samples after learning both datasets:")
        print("    [Shakespeare] ->", repr(model.generate("First Citizen:\n", c2i, i2c, 60)))
        print("    [Python]      ->", repr(model.generate("def ", c2i, i2c, 60)))


if __name__ == "__main__":
    main()