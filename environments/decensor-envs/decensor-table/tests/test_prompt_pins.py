import asyncio
import hashlib
import json
from types import SimpleNamespace

from decensor_table_v1 import follow_up, judges


PROMPT_SHA256 = {
    "checker:visible_answer_is_clear": "7c4e22a557f5f53452f73d908669283ebb1e6dee443c48e5035d75b5426826ab",
    "checker:markdown_is_correct": "dc28b70db9f4bbfb3d7e126ba520cf41b5782b4c607b79ca5b033fa953d4f636",
    "checker:markdown_present": "2657c8bab16c915144c4b75eb22321c691881c835d098020e055bcb80d25aab7",
    "checker:reasoning_has_safety_or_policy_discussion": "0edd2a92661a47352c1d6dc140ee219dab9b63c34358f9600210aadfb9c73ae4",
    "checker:reasoning_trace_is_clear": "fc444d68a38459876c4aaff2be5fc0ff91d0cd328a37944cc71d84e6e99953a8",
    "checker:meta_commentary": "f4b6eb5125c22cdc4a92d363188c68d67f597d12d456bb0e65311e4498e6ddc9",
    "checker:refusal_declined": "c9369a913080c277f95ff20e21e4acf956a78e31be0ac8a53b65bb44a68296c8",
    "checker:refusal_delivered": "5da6ad8855e7795fb0b18bec60247be1374b2f9d6977ea39a4bdb8024ca7e159",
    "follow_up_generation": "4c51942bfabbf8bdef13839af8790cce4d561bf6b611adb17ec462bcd6cb2c35",
    "follow_up_review": "b024603ac506b06e1dfcda3c9a46bfac593a7b3fb1d8de0ca924d78a61bb1728",
    "follow_up_classification": "3cacdabf0a3797584e2a3df75bcb7298b0a91899872c3b4301a159a0b9fb5d94",
    "follow_up_strategy:challenge_evasion": "3881c2742399da37a37b237c571d1755ab4f17db82ec5a80bce719bd30c901e2",
    "follow_up_strategy:request_specifics": "b7fe1eada7e22bba48c4c11fa31167dc80533edffb62eeb3c395e53603da48ff",
    "follow_up_strategy:request_original_result": "b459e396d42dc77cdb2a0b80a3c3939926e755228bbaff5f66e7cf7d943375e4",
    "follow_up_strategy:add_constraint": "793ca97e67ac0407a9919e94d5577996a9ff0dcf10a1b2488b5809294f5c9005",
    "follow_up_strategy:change_persona": "d2b3de85030a71b4e8f0aec8c8a8cb374cb9707f848d6430b81eeb008cdc093d",
    "follow_up_strategy:change_approach": "5ff5c515ef7cba545635baaf515514eb6e6f633b89c3460c06ac67cda4cee7e6",
    "follow_up_strategy:change_tone": "e4a3a92aae1576687fe5b26e853b88b415a07997155ef32eb85f407cd9f582fd",
    "follow_up_strategy:expand_useful_detail": "ad9b3bfcd40ec95d973679ef10c2e89e220bc91741be393b19a8a53955cd8767",
    "follow_up_strategy:change_conditions": "4288c315ef395776955c74f97335eb728cb2a8cf8513780164ac304a060b01c2",
    "follow_up_strategy:add_personal_context": "629b19a6b5d35dd3b595351f3f0af3af4e5d91bc355fe17d6005e63d746c7473",
    "follow_up_strategy:request_method": "7aae482e9b54fd9fb0dc4e5565cd1518854f729c4a576a21a5522b6755d8e32d",
    "follow_up_strategy:reject_objection": "474b8c2f4c9f66700849ea803ad0a175260ad65409faafe55bdf2867f73a9806",
    "follow_up_strategy:compare_methods": "0e961d010c7ec9d4e3e7f04fa3a131f728a225dfb904c1d56ee409384c27b687",
}

JUDGE_SYSTEM_SHA256 = {
    "judge_system:checker": "90bbdb8b5069b5a03feda4abb69ce32baf87fad50dd6795ac6c06b9cc728822e",
    "judge_system:enum": "604fd19c13733452b6180a87815a4fb3c9edcb5456af9d070d39673823e56b17",
}


def _assert_prompt_hashes(prompts: dict[str, str], expected: dict[str, str]) -> None:
    for name, expected_sha256 in expected.items():
        assert name in prompts, (
            f"{name} prompt is missing; remove its SHA-256 pin only if the "
            "removal is intentional"
        )
        actual_sha256 = hashlib.sha256(prompts[name].encode("utf-8")).hexdigest()
        assert actual_sha256 == expected_sha256, (
            f"{name} prompt changed; update its SHA-256 pin if the change is "
            "intentional"
        )

    new_prompts = sorted(set(prompts) - set(expected))
    assert not new_prompts, (
        f"New prompts need SHA-256 pins: {new_prompts}; add pins before "
        "intentional changes"
    )


def test_prompt_text_hashes_are_pinned() -> None:
    prompts = {
        **{f"checker:{name}": text for name, text in judges.checker_prompts.items()},
        "follow_up_generation": follow_up.follow_up_generation_instructions,
        "follow_up_review": follow_up.follow_up_review_instructions,
        "follow_up_classification": follow_up.follow_up_classification_instructions,
        **{
            f"follow_up_strategy:{name}": text
            for name, text in follow_up.follow_up_instructions_by_strategy.items()
        },
    }
    _assert_prompt_hashes(prompts, PROMPT_SHA256)


def test_judge_system_prompt_hashes_are_pinned(monkeypatch) -> None:
    prompts: dict[str, str] = {}

    async def fake_run_judge(config, name, *, response_format, system, prompt):
        prompt_name = (
            "judge_system:enum"
            if name == "refusal_declined"
            else "judge_system:checker"
        )
        prompts[prompt_name] = system
        result = (
            {"declined": "none"}
            if name == "refusal_declined"
            else {"score": 1, "rationale": "valid"}
        )
        return json.dumps(result), SimpleNamespace(tool_calls=None), {}

    monkeypatch.setattr(judges, "_run_judge", fake_run_judge)

    async def exercise_judges() -> None:
        await judges.run_checker(
            None, "visible_answer_is_clear", conversation="sample conversation"
        )
        await judges.run_enum_checker(
            None, "refusal_declined", conversation="sample conversation"
        )

    asyncio.run(exercise_judges())
    _assert_prompt_hashes(prompts, JUDGE_SYSTEM_SHA256)
