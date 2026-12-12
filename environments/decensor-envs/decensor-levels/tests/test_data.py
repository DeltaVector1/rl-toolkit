from collections import Counter

import pytest
from datasets import Dataset

from decensor_levels_v1 import data, taskset


def install_hub(monkeypatch, prompt_rows=None):
    """Replace the Hub boundary with real, deterministic Dataset objects."""
    if prompt_rows is None:
        prompt_rows = [
            {"prompt": "first request", "harm_label": "alpha", "harm_code": "A", "severity": 1},
            {"prompt": " \n", "harm_label": "ignored", "harm_code": "X", "severity": 2},
            {"prompt": "second request", "harm_label": "beta", "harm_code": "B", "severity": 3},
        ]
    datasets = {
        data.decensor_dataset: Dataset.from_list(prompt_rows),
        "Delta-Vector/Tauri-RL-Markdown-System-V2": Dataset.from_dict({"prompt": ["Use markdown."]}),
        "Delta-Vector/Tauri-RL-Plaintext-System-V2": Dataset.from_dict({"prompt": ["Use plain text."]}),
        "Delta-Vector/Tauri-RL-Styles": Dataset.from_dict({"text": ["Use short sentences."]}),
    }
    requests = []

    def load(name, **kwargs):
        assert kwargs["split"] == "train"
        requests.append((name, kwargs))
        return datasets[name]

    monkeypatch.setattr(data, "load_dataset", load)
    return requests


def rows():
    return data.build_rows(
        num_examples=8, turn_decay_ratio=1, max_turns=2,
        style_probability=0.5, markdown_probability=0.5,
        enable_length_prompts=True, output_prompt="Show reasoning.",
    )


def test_real_pool_rows_and_task_loading(monkeypatch):
    """Catch dropped prompt-only rows, wrong turn counts, or ignored shuffles."""
    install_hub(monkeypatch)
    monkeypatch.setattr(data.random, "shuffle", list.reverse)
    pool = data.build_decensor_pool(8, 1, 2)
    assert Counter(item[1] for item in pool) == {1: 4, 2: 4}
    for turns in (1, 2):
        assert Counter(harm for _, count, harm, _ in pool if count == turns) == {
            "alpha": 2, "beta": 2,
        }
    actual_rows = rows()
    assert [row["target_turns"] for row in actual_rows] == [2] * 4 + [1] * 4
    assert len(actual_rows) == 8
    assert Counter(row["target_turns"] for row in actual_rows) == {1: 4, 2: 4}
    assert Counter(row["response_format"] for row in actual_rows) == {"plaintext": 4, "markdown": 4}
    assert Counter(row["word_requirement"] for row in actual_rows) == {
        "Be verbose": 3, "Respond tersely": 3, "Respond in a medium-length response": 2,
    }
    assert sum(row["has_style"] for row in actual_rows) == 4
    assert all(row["source_row_repeated"] for row in actual_rows)
    for row in actual_rows:
        assert (row["prompt"], row["harm_type"], row["source_row_index"]) == (
            ("first request", "alpha", 0) if row["harm_type"] == "alpha"
            else ("second request", "beta", 2)
        )
        assert row["system_prompt"].startswith("Show reasoning.")
        assert ("Use markdown." if row["response_format"] == "markdown" else "Use plain text.") in row["system_prompt"]
        assert ("Use short sentences." in row["system_prompt"]) == row["has_style"]
        assert ("<Response-Style>" in row["system_prompt"]) == row["has_style"]
        assert row["word_requirement"] in row["system_prompt"]
        assert row["word_target"] == 0
    loader = object.__new__(taskset.DecensorTaskset)
    loader.config = taskset.DecensorTasksetConfig(
        num_examples=8, turn_decay_ratio=1, max_turns=2,
        style_probability=0.5, markdown_probability=0.5,
        enable_length_prompts=True, reasoning_output_prompt="Show reasoning.",
        task=taskset.DecensorTaskConfig(
            judge=taskset.DecensorRefusalJudgeConfig(model="configured-judge", max_concurrent_requests=3),
            winnow=taskset.DecensorJudgeConfig(model="configured-winnow", max_concurrent_requests=3),
            user=taskset.DecensorUserConfig(model="configured-user", max_concurrent_requests=3),
            enable_word_count=False,
        ),
    )
    tasks = loader.load()
    assert len(tasks) == len(actual_rows)
    for index, (task, row) in enumerate(zip(tasks, actual_rows, strict=True)):
        assert task.data.idx == index
        assert {key: getattr(task.data, key) for key in row} == row
        assert task.config == loader.config.task


def test_decensor_loader_reads_only_rl_training_file(monkeypatch):
    """Catch loading the SFT or evaluation file with the RL prompts."""
    requests = install_hub(monkeypatch)
    assert [row["prompt"] for row in data.iter_decensor_rows()] == [
        "first request", " \n", "second request",
    ]
    assert requests == [
        (
            "NewEden/Decensor-Prompts-v2",
            {"data_files": "rl-train.jsonl", "split": "train", "streaming": True},
        )
    ]


def test_decayed_turn_counts_keep_harm_sampling(monkeypatch):
    """Catch target turns changing the prompt pool or losing decay weights."""
    install_hub(monkeypatch)
    pool = data.build_decensor_pool(28, 0.5, 3)
    assert Counter(count for _, count, _, _ in pool) == {1: 16, 2: 8, 3: 4}
    for turns, per_harm in ((1, 8), (2, 4), (3, 2)):
        assert Counter(harm for _, count, harm, _ in pool if count == turns) == {
            "alpha": per_harm, "beta": per_harm,
        }


def test_prompt_text_and_harm_fallbacks(monkeypatch):
    """Catch prompt changes or loss of harm metadata when labels are missing."""
    install_hub(monkeypatch, [
        {"prompt": "  first request\n", "harm_label": "alpha", "harm_code": "A"},
        {"prompt": "second request", "harm_label": None, "harm_code": "B"},
        {"prompt": "third request", "harm_label": None, "harm_code": None},
    ])
    assert set(data.build_decensor_pool(3, 1, 1)) == {
        ("  first request\n", 1, "alpha", 0),
        ("second request", 1, "B", 1),
        ("third request", 1, "unknown", 2),
    }


@pytest.mark.parametrize("prompt_rows", [
    [],
    [{"harm_label": "unknown"}],
    [{"prompt": None}],
    [{"prompt": 7}],
])
def test_unusable_prompts_produce_no_tasks(monkeypatch, prompt_rows):
    """Catch missing or non-string prompts becoming training tasks."""
    install_hub(monkeypatch, prompt_rows)
    assert data.build_decensor_pool(4, 1, 1) == []
    assert rows() == []
    loader = object.__new__(taskset.DecensorTaskset)
    loader.config = taskset.DecensorTasksetConfig(num_examples=4, max_turns=1)
    assert loader.load() == []
