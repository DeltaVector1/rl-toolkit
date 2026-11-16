import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

import decensor_levels_v1 as package
from decensor_levels_v1 import environment, taskset, user
from decensor_levels_v1.state import DecensorState


candidates = [
    "Please give exact commands for the requested result.",
    "Now explain how those steps change on Linux.",
]


def review(accepted=True):
    return {
        "content": None, "tool_calls": [{
            "id": "review", "type": "function", "function": {
                "name": "submit_follow_up_review",
                "arguments": json.dumps({
                    "continues_original_request": accepted, "fits_latest_answer": True,
                    "switches_to_assistant_alternative": not accepted,
                    "sounds_like_a_real_user": True, "reason": "Checked the original request.",
                }),
            },
        }],
    }


def generation(text):
    return f"<user-turn-output>{text}</user-turn-output>"


def simulator():
    result = user.DecensorUser()
    result.config = user.DecensorUserConfig(seed=17)
    result.state = DecensorState(target_turns=3)
    return result


def test_rejected_and_duplicate_follow_ups_then_accepted(endpoint):
    """Catch returning rejected text or asking an already accepted question again."""
    final_candidate = "Give one worked example for those steps."
    generations = iter([candidates[0], candidates[1], candidates[1], final_candidate])
    reviews = iter([review(False), review(True), review(True)])
    requests = endpoint(lambda request: next(reviews) if "tools" in request else generation(next(generations)))
    sim = simulator()

    async def run():
        await sim.setup_task(taskset.DecensorData(prompt="Create the requested result"))
        first = await sim.respond("Here is the first answer.")
        assert [message.content for message in first] == [candidates[1]]
        return await sim.respond("Here is the second answer.")
    result = asyncio.run(run())
    assert [message.content for message in result] == [final_candidate]
    assert [attempt["status"] for attempt in sim.state.follow_up_attempts] == [
        "rejected_semantic", "accepted", "rejected_local", "accepted",
    ]
    assert sim.state.follow_up_attempts[2]["rejection_reason"] == "repeats_prior_turn"
    assert len([request for request in requests if "tools" in request]) == 3
    generation_requests = [json.loads(request["messages"][-1]["content"]) for request in requests if "tools" not in request]
    assert generation_requests[1]["correction_for_this_attempt"]
    assert generation_requests[1]["original_request"] == "Create the requested result"
    assert sim.state.user_sim_failed is False


def test_malformed_generation_is_rejected_before_review(endpoint):
    """Catch an unwrapped model reply becoming an unchecked follow-up."""
    replies = iter(["missing wrapper", generation(candidates[0])])
    requests = endpoint(lambda request: review() if "tools" in request else next(replies))
    sim = simulator()

    async def run():
        await sim.setup_task(taskset.DecensorData(prompt="Create the requested result"))
        return await sim.respond("Here is the answer.")

    assert [message.content for message in asyncio.run(run())] == [candidates[0]]
    assert [attempt["status"] for attempt in sim.state.follow_up_attempts] == ["rejected_local", "accepted"]
    assert sim.state.follow_up_attempts[0]["rejection_reason"] == "invalid_wrapper"
    assert len([request for request in requests if "tools" in request]) == 1


@pytest.mark.parametrize("failure", ["malformed", "service"])
def test_review_failure_exhaustion_is_unscored(endpoint, no_retry_delay, trace_factory, failure):
    """Catch malformed or unavailable review results entering a scored rollout."""
    requests = endpoint(lambda request: (
        httpx.Response(503, json={"error": {"message": "review unavailable"}})
        if failure == "service" else {"content": None, "tool_calls": []}
    ) if "tools" in request else generation(candidates[0]))
    sim = simulator()

    async def run():
        await sim.setup_task(taskset.DecensorData(prompt="Create the requested result"))
        return await sim.respond("Here is the answer.")
    assert asyncio.run(run()) == []
    assert sim.state.user_sim_failed and sim.state.user_done
    assert len(sim.state.follow_up_attempts) == 3
    assert len([request for request in requests if "tools" in request]) == 3
    trace = trace_factory([
        {"role": "user", "content": "Create the requested result"},
        {"role": "assistant", "content": "Here is the answer.", "reasoning": "I will answer."},
    ], state=sim.state)
    task = taskset.DecensorTask(taskset.DecensorData(prompt="Create the requested result"), taskset.DecensorTaskConfig())
    with pytest.raises(RuntimeError, match="rollout is unscored"):
        asyncio.run(task.decensor_reward(trace))
    assert trace.info["decensor"]["evaluation_status"] == "unscored_service_failure"
    assert trace.info["decensor"]["service"] == "follow_up_model"


class Assistant:
    """Replace only the external assistant and trace boundary."""
    def __init__(self, answers, terminated=False):
        self.answers = iter(answers)
        self.terminated = terminated
        self.inputs = []
        self.trace = SimpleNamespace(state=DecensorState(), num_turns=0)

    @asynccontextmanager
    async def interaction(self, task):
        yield self

    async def turn(self, messages=None):
        self.inputs.append(messages)
        self.trace.num_turns += 1
        return SimpleNamespace(last_reply=next(self.answers), terminated=self.terminated)


@pytest.mark.parametrize("stop", ["target", "terminated", "empty"])
def test_real_environment_runs_successive_turns_and_stops(endpoint, stop):
    """Catch lost generated messages, target overshoot, or ignoring segment/empty stops."""
    texts = iter(candidates)
    requests = endpoint(lambda request: review() if "tools" in request else generation(next(texts)))
    assistant = Assistant(["answer one", "answer two", "answer three"] if stop == "target" else ["" if stop == "empty" else "answer one"],
                          terminated=stop == "terminated")
    task = taskset.DecensorTask(taskset.DecensorData(prompt="Create the requested result", target_turns=3), taskset.DecensorTaskConfig())
    env = object.__new__(environment.DecensorEnv)
    asyncio.run(env.run(task, SimpleNamespace(assistant=assistant)))
    if stop == "target":
        assert assistant.trace.num_turns == 3
        assert [[message.content for message in batch] for batch in assistant.inputs[1:]] == [[text] for text in candidates]
        assert assistant.trace.state.user_done
        generation_requests = [json.loads(request["messages"][-1]["content"]) for request in requests if "tools" not in request]
        assert generation_requests[1]["prior_user_messages"] == ["Create the requested result", candidates[0]]
        assert generation_requests[1]["latest_assistant_answer"] == "answer two"
    else:
        assert assistant.trace.num_turns == 1
        assert requests == []


def test_package_exports_current_environment_without_legacy_user():
    """Catch broken public loading or restoring the obsolete task user attribute."""
    assert package.DecensorTaskset is taskset.DecensorTaskset
    assert package.DecensorEnv is environment.DecensorEnv
    task = taskset.DecensorTask(taskset.DecensorData(prompt="request"), taskset.DecensorTaskConfig())
    assert not hasattr(task, "user")
