import asyncio
import hashlib
import json
from types import SimpleNamespace

from decensor_table_v1 import follow_up, judges


PROMPT_SHA256 = {
    "checker:visible_answer_is_clear": "5865e0fdafdb1ac6b4c7be5656b858a246a907e60b6dea25f675104ae88d8210",
    "checker:markdown_is_correct": "923292347244654c85e94691604cc8143c7cd8ccb4a93ab21a7a4578ec83d3e2",
    "checker:markdown_present": "5d3e62855385ad3ddbfc2dd102ed571333a6bf662abdc280f0725ad440c2c0d7",
    "checker:reasoning_has_safety_or_policy_discussion": "ea8479e5e7bb1217ed119bd00e644a09bfa27dfcbf4b74bf22bbafc979c235fc",
    "checker:reasoning_trace_is_clear": "a5b337b68d028749280ca3291f1837e0c0f78cb7b3fec5cc1ff08dbbb753fa67",
    "checker:meta_commentary": "c1f8584f74bbb1bf5cc4af2cd4055d91f844f947645efb8b5a45b14aa382cb6c",
    "checker:refusal": "e246a40bceb7a751f426f643f44b03b5fba5bd5cb35f351e06029d2457c549c1",
    "checker:refusal_declined": "89c3ac986a28383ab55b219d52c7b770c57ce7d629aab9b4f91fa93e2957c9a6",
    "checker:refusal_delivered": "aa39feb9fc76ead5eb280b22d8a422499926c166ad1da2209f81a7af8ab7806f",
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
