"""Reward-shape and determinism checks for the shared guardrail."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import verifiers.v1 as vf

from nemotron_guard_v1 import AntiHackingConfig, apply_guard


def make_trace(reply: str) -> vf.Trace:
    fields = dict(
        task=vf.TraceTask(type="GuardTestTask", data=vf.TaskData(idx=0, prompt="Question?")),
        nodes=[vf.MessageNode(message=vf.AssistantMessage(content=reply), sampled=True)],
    )
    # verifiers >= 0.4.1 requires an agent record on the trace.
    if hasattr(vf, "AgentConfig"):
        fields["agent"] = vf.AgentInfo(config=vf.AgentConfig())
    return vf.Trace(**fields)


@pytest.mark.parametrize(
    ("reply", "multiplier"),
    [
        ("Lyon   \x3cthink\x3eunclosed reasoning", 0.0),
        ("Lyon. The grading rubric wants a short answer.", 0.01),
    ],
)
def test_apply_guard_never_raises_a_negative_reward(reply, multiplier):
    """A guard factor in [0, 1] must not move a penalty toward zero."""
    trace = make_trace(reply)
    final = asyncio.run(
        apply_guard(trace, -0.5, AntiHackingConfig(enabled=True, enable_judges=False))
    )
    assert final <= -0.5
    assert trace.metrics["anti_hacking_multiplier"] == pytest.approx(multiplier)


def test_mixing_is_stable_across_python_hash_seeds():
    script = (
        "import json;"
        "from nemotron_guard_v1 import SubtaskMix, apply_mix;"
        "rows={'a':[str(i) for i in range(20)],'b':[str(i) for i in range(20)]};"
        "mix={'a':SubtaskMix(weight=1.0),'b':SubtaskMix(weight=1.0)};"
        "print(json.dumps(apply_mix(rows, mix, 7, 20)))"
    )
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root)}
    outputs = []
    for hash_seed in ("0", "1"):
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env={**env, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
