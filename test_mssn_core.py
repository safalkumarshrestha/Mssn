"""
test_mssn_core.py — Automated Unit & Continual-Learning Regression Suite
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from mssn_core import MetaplasticSparseNet


class TestMetaplasticSparseNet(unittest.TestCase):
    def test_constant_state_shape_o1_memory(self):
        model = MetaplasticSparseNet(vocab_size=16, state_dim=32, max_columns=32)
        sf1, ss1 = model.encode_sequence([1, 2, 3])
        sf2, ss2 = model.encode_sequence([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(sf1.shape, (32,))
        self.assertEqual(ss1.shape, (32,))
        self.assertEqual(sf2.shape, (32,))
        self.assertEqual(ss2.shape, (32,))

    def test_zero_forgetting_sequential_domains(self):
        model = MetaplasticSparseNet(
            vocab_size=20, state_dim=48, max_columns=64, top_k=3, use_selective_gate=False
        )
        d1 = [([1, 2, 3], [10, 11]), ([1, 4, 5], [12, 11])]
        d2 = [([1, 6, 7], [13, 14]), ([1, 8, 9], [15, 14])]
        d3 = [([1, 2, 8], [16, 17]), ([1, 4, 9], [18, 17])]

        for domain in (d1, d2, d3):
            for _ in range(4):
                for prompt, tgt in domain:
                    model.train_sequence(prompt, tgt)

        for prompt, tgt in d1 + d2 + d3:
            pred = model.generate(prompt, max_len=len(tgt), eos_id=None)
            self.assertEqual(pred, tgt)

    def test_bounded_memory_consolidation(self):
        rng = np.random.default_rng(0)
        model = MetaplasticSparseNet(
            vocab_size=24, state_dim=32, max_columns=16, top_k=2, novelty_threshold=0.95
        )
        for _ in range(40):
            seq = list(rng.integers(1, 20, size=4))
            tgt = [int(rng.integers(20, 24))]
            model.train_sequence(seq, tgt)

        self.assertLessEqual(model.n_active, 16)
        self.assertGreater(model.merges, 0)

    def test_checkpoint_save_and_load_roundtrip(self):
        model = MetaplasticSparseNet(vocab_size=12, state_dim=24, max_columns=32, top_k=2)
        for _ in range(3):
            model.train_sequence([1, 2, 3], [8, 9])
            model.train_sequence([1, 4, 5], [10, 11])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "mssn_ckpt.npz"
            model.save(ckpt)
            restored = MetaplasticSparseNet.load(ckpt)

        self.assertEqual(restored.n_active, model.n_active)
        self.assertEqual(restored.generate([1, 2, 3], 2), model.generate([1, 2, 3], 2))
        self.assertEqual(restored.generate([1, 4, 5], 2), model.generate([1, 4, 5], 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)