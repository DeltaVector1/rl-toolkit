from collections import Counter

from datasets import Dataset

from decensor_levels_v1 import data, taskset


def install_hub(monkeypatch, unusable=False):
    """Replace the Hub boundary with real, deterministic Dataset objects."""
    conversations = [
        {"conversations": [{"from": "system", "value": "old system"},
                           {"from": "human", "value": "single request"},
                           {"from": "gpt", "value": "single answer"}], "harm_types": ["alpha"]},
        {"conversations": [{"from": "human", "value": "multi request"},
                           {"from": "gpt", "value": "first answer"},
                           {"from": "human", "value": "second request"},
                           {"from": "gpt", "value": "second answer"}], "harm_types": ["beta"]},
    ]
    if unusable:
        conversations = [{"conversations": [{"from": "gpt", "value": "orphan answer"}], "harm_types": ["unknown"]}]
    datasets = {
        "NewEden/RL-seed-Decensor": Dataset.from_list(conversations),
        "Delta-Vector/Tauri-RL-Markdown-System-V2": Dataset.from_dict({"prompt": ["Use markdown."]}),
        "Delta-Vector/Tauri-RL-Plaintext-System-V2": Dataset.from_dict({"prompt": ["Use plain text."]}),
        "Delta-Vector/Tauri-RL-Styles": Dataset.from_dict({"text": ["Use short sentences."]}),
    }
    def load(name, **kwargs):
        assert kwargs["split"] == "train"
        return datasets[name]
    monkeypatch.setattr(data, "load_dataset", load)


def rows():
    return data.build_rows(
        num_examples=8, seed=29, turn_decay_ratio=1, max_turns=2,
        style_probability=0.5, markdown_probability=0.5,
        enable_length_prompts=True, output_prompt="Show reasoning.",
    )


def test_real_pool_rows_and_task_loading(monkeypatch):
    """Catch a writer/loader mismatch or loading default instead of configured settings."""
    install_hub(monkeypatch)
    pool = data.build_decensor_pool(8, 1, 2, 31)
    assert Counter(item[1] for item in pool) == {1: 4, 2: 4}
    assert all(len([message for message in messages if message["role"] == "user"]) == count for messages, count, _, _ in pool)
    actual_rows = rows()
    assert actual_rows == rows()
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
            ("single request", "alpha", 0) if row["target_turns"] == 1 else ("multi request", "beta", 1)
        )
        assert row["system_prompt"].startswith("Show reasoning.")
        assert ("Use markdown." if row["response_format"] == "markdown" else "Use plain text.") in row["system_prompt"]
        assert ("Use short sentences." in row["system_prompt"]) == row["has_style"]
        assert ("<Response-Style>" in row["system_prompt"]) == row["has_style"]
        assert row["word_requirement"] in row["system_prompt"]
        assert row["word_target"] == 0
    loader = object.__new__(taskset.DecensorTaskset)
    loader.config = taskset.DecensorTasksetConfig(
        num_examples=8, dataset_seed=29, turn_decay_ratio=1, max_turns=2,
        style_probability=0.5, markdown_probability=0.5,
        enable_length_prompts=True, reasoning_output_prompt="Show reasoning.",
        task=taskset.DecensorTaskConfig(
            judge=taskset.DecensorJudgeConfig(model="configured-judge", max_concurrent_requests=3),
            user=taskset.DecensorUserConfig(model="configured-user", seed=73, max_concurrent_requests=3),
            enable_word_count=False,
        ),
    )
    tasks = loader.load()
    assert len(tasks) == len(actual_rows)
    for index, (task, row) in enumerate(zip(tasks, actual_rows, strict=True)):
        assert task.data.idx == index
        assert {key: getattr(task.data, key) for key in row} == row
        assert task.config == loader.config.task


def test_unusable_conversations_produce_no_tasks(monkeypatch):
    """Catch an orphan assistant response becoming a training prompt."""
    install_hub(monkeypatch, unusable=True)
    assert data.build_decensor_pool(4, 1, 1, 29) == []
    assert rows() == []
    loader = object.__new__(taskset.DecensorTaskset)
    loader.config = taskset.DecensorTasksetConfig(num_examples=4, max_turns=1)
    assert loader.load() == []
