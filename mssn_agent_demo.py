"""
mssn_agent_demo.py — Live Continual-Learning Agent Powered by mssn_core
=====================================================================
Demonstrates an agent that learns new tool-use workflows and user corrections
online in real time without replay buffers, retraining, or forgetting prior skills.
"""

from __future__ import annotations
import tempfile
import time
from pathlib import Path

from mssn_core import MetaplasticSparseNet


TOKENS = [
    "<PAD>", "<BOS>", "<EOS>",
    # User intents & entities
    "CHECK", "EMAIL", "CALENDAR", "MEETING", "DEPLOY", "LOGS",
    "CODE", "TESTS", "SUMMARIZE", "URGENT", "DAILY", "PROD",
    # Tool actions
    "TOOL_GMAIL", "TOOL_CAL", "TOOL_BASH", "TOOL_GIT", "TOOL_REPORT",
    "ARG_INBOX", "ARG_TODAY", "ARG_PYTEST", "ARG_MAIN", "ARG_BRIEF",
    "NOTIFY_SLACK", "ARCHIVE",
]
TOK2ID = {t: i for i, t in enumerate(TOKENS)}
ID2TOK = {i: t for i, t in enumerate(TOKENS)}


class ContinualAgent:
    def __init__(self):
        self.brain = MetaplasticSparseNet(
            vocab_size=len(TOKENS),
            state_dim=48,
            max_columns=128,
            top_k=3,
            novelty_threshold=0.95,
            use_selective_gate=False,
            seed=7,
        )
        self.eos = TOK2ID["<EOS>"]

    @staticmethod
    def _enc(words: list[str]) -> list[int]:
        return [TOK2ID["<BOS>"]] + [TOK2ID[w] for w in words]

    def act(self, intent: list[str], max_steps: int = 4) -> list[str]:
        ids = self.brain.generate(self._enc(intent), max_len=max_steps, eos_id=self.eos)
        return [ID2TOK[i] for i in ids if i != self.eos]

    def learn_from_feedback(self, intent: list[str], expected_plan: list[str], repeats: int = 3):
        prompt = self._enc(intent)
        target = [TOK2ID[w] for w in expected_plan] + [self.eos]
        for _ in range(repeats):
            self.brain.train_sequence(prompt, target)


def run_live_agent_session():
    agent = ContinualAgent()

    phases = [
        ("Phase 1: Workspace Basics", [
            (["CHECK", "EMAIL"], ["TOOL_GMAIL", "ARG_INBOX"]),
            (["CHECK", "CALENDAR"], ["TOOL_CAL", "ARG_TODAY"]),
            (["SUMMARIZE", "MEETING"], ["TOOL_REPORT", "ARG_BRIEF"]),
        ]),
        ("Phase 2: DevOps & Engineering", [
            (["CODE", "TESTS"], ["TOOL_BASH", "ARG_PYTEST"]),
            (["DEPLOY", "PROD"], ["TOOL_GIT", "ARG_MAIN", "NOTIFY_SLACK"]),
            (["CHECK", "LOGS"], ["TOOL_BASH", "ARG_MAIN"]),
        ]),
        ("Phase 3: Custom User Preferences", [
            (["URGENT", "EMAIL"], ["TOOL_GMAIL", "ARG_INBOX", "NOTIFY_SLACK"]),
            (["DAILY", "CALENDAR"], ["TOOL_CAL", "ARG_TODAY", "ARCHIVE"]),
        ]),
    ]

    t0 = time.perf_counter()
    all_episodes = []
    for phase_name, episodes in phases:
        print(f"\n=== {phase_name} ===")
        for intent, expected in episodes:
            before = agent.act(intent)
            agent.learn_from_feedback(intent, expected)
            after = agent.act(intent)
            print(f"  Intent {intent} | Before: {before} -> Learned: {after}")
        all_episodes.extend(episodes)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Verify zero forgetting across ALL phases after Phase 3
    print("\n=== Retention Check Across All 8 Skills (No Replay, No Task IDs) ===")
    passed = 0
    for intent, expected in all_episodes:
        pred = agent.act(intent)
        ok = pred == expected
        passed += int(ok)
        status = "PASS" if ok else f"FAIL (got {pred})"
        print(f"  {str(intent):<28} -> {str(pred):<42} [{status}]")

    # Save & reload brain checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "agent_brain.npz"
        agent.brain.save(ckpt)
        reloaded = MetaplasticSparseNet.load(ckpt)
        reloaded_ok = all(
            [ID2TOK[i] for i in reloaded.generate(agent._enc(intent), 4, agent.eos) if i != agent.eos] == expected
            for intent, expected in all_episodes
        )

    print("-" * 78)
    print(
        f"Retention: {passed}/{len(all_episodes)} ({100.0 * passed / len(all_episodes):.1f}%) | "
        f"Total Session Time: {elapsed_ms:.1f} ms | "
        f"Active Params/Step: {agent.brain.active_params_per_step():,} | "
        f"Columns: {agent.brain.n_active}/{agent.brain.max_columns} | "
        f"Checkpoint Reload: {'OK' if reloaded_ok else 'FAIL'}"
    )


if __name__ == "__main__":
    run_live_agent_session()