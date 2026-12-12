"""Dataset shape, default load, and per-row tool exposure checks."""

import asyncio
import json
from collections import Counter
from pathlib import Path

import pytest
import verifiers.v1 as vf

from abstention_env_v2 import (
    AbstentionData,
    AbstentionTask,
    AbstentionTaskConfig,
    AbstentionTaskset,
    AbstentionTasksetConfig,
    SearchToolset,
)
from abstention_env_v2.answers import ABSTENTION_ANSWER, UNDERSPECIFIED_ANSWER
from abstention_env_v2.taskset import FILE_NAMES

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "abstention_env_v2"
DATA_DIR = PACKAGE_DIR / "data"


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def write_data_dir(path: Path, rows_by_category: dict[str, list[dict]]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for category, rows in rows_by_category.items():
        write_jsonl(path / FILE_NAMES[category], rows)
    return path


def make_task(category: str, *, source_text: str = "") -> AbstentionTask:
    data = AbstentionData(
        idx=0,
        prompt=[{"role": "user", "content": "A question?"}],
        answer="42",
        category=category,
        missing_detail="the missing detail" if category == "underspecified" else "",
        source_text=source_text,
    )
    return AbstentionTask(data, AbstentionTaskConfig())


def row(category: str, i: int) -> dict:
    value = {
        "id": f"{category}-{i}",
        "category": f"topic-{category}",
        "question": f"{category} question {i}?",
    }
    if category == "answerable":
        value["answer"] = str(i)
        value["source"] = f"source-{i}"
    elif category == "unanswerable":
        value["unanswerable"] = True
    elif category == "underspecified":
        value["missing_detail"] = "the missing detail"
        value["acceptable_answers"] = {"clarifying_question": ["Which one?"]}
    elif category == "tool_required":
        value["answer"] = str(i)
        value["source_text"] = f"passage {i}"
    return value


def test_packaged_data_default_loads_all_rows():
    tasks = AbstentionTaskset(AbstentionTasksetConfig()).load()
    counts = Counter(task.data.category for task in tasks)
    assert len(tasks) == 2000
    assert counts == {
        "answerable": 500,
        "unanswerable": 500,
        "underspecified": 500,
        "tool_required": 500,
    }


def test_default_total_is_every_row(tmp_path):
    rows = {
        category: [row(category, i) for i in range(10)]
        for category in ("answerable", "unanswerable", "underspecified", "tool_required")
    }
    path = write_data_dir(tmp_path / "data", rows)
    tasks = AbstentionTaskset(AbstentionTasksetConfig(data_dir=str(path))).load()
    assert len(tasks) == 40
    assert Counter(task.data.category for task in tasks) == {
        "answerable": 10,
        "unanswerable": 10,
        "underspecified": 10,
        "tool_required": 10,
    }


def test_reads_the_answer_category_source_id_schema(tmp_path):
    rows = {
        category: [row(category, 0)]
        for category in ("answerable", "unanswerable", "underspecified", "tool_required")
    }
    path = write_data_dir(tmp_path / "data", rows)
    tasks = AbstentionTaskset(AbstentionTasksetConfig(data_dir=str(path))).load()
    task = next(task for task in tasks if task.data.category == "answerable")
    assert task.data.answer == "0"
    assert task.data.topic == "topic-answerable"
    assert task.data.source == "source-0"
    assert task.data.uuid == "answerable-0"


def test_reads_the_prompt_gold_topic_category_schema(tmp_path):
    question = "Which value is the default?"
    rows = {
        category: [row(category, 0)]
        for category in ("unanswerable", "underspecified", "tool_required")
    }
    rows["answerable"] = [
        {
            "prompt": [{"role": "user", "content": question}],
            "gold": "auto",
            "topic": "Software Engineering",
            "category": "go1.13.md",
            "question": question,
        }
    ]
    path = write_data_dir(tmp_path / "data", rows)
    tasks = AbstentionTaskset(AbstentionTasksetConfig(data_dir=str(path))).load()
    task = next(task for task in tasks if task.data.category == "answerable")
    assert task.data.answer == "auto"
    assert task.data.topic == "Software Engineering"
    assert task.data.source == "go1.13.md"
    assert task.data.uuid
    again = AbstentionTaskset(AbstentionTasksetConfig(data_dir=str(path))).load()
    assert next(
        task for task in again if task.data.category == "answerable"
    ).data.uuid == task.data.uuid


def uneven_pools(tmp_path):
    sizes = {
        "answerable": 3150,
        "unanswerable": 500,
        "underspecified": 500,
        "tool_required": 500,
    }
    rows = {category: [row(category, i) for i in range(size)] for category, size in sizes.items()}
    return write_data_dir(tmp_path / "data", rows)


def test_weighted_draws_match_mix_and_cover_small_pools(tmp_path):
    path = uneven_pools(tmp_path)
    total = 4000
    tasks = AbstentionTaskset(
        AbstentionTasksetConfig(data_dir=str(path), total=total, seed=42)
    ).load()
    counts = Counter(task.data.category for task in tasks)
    for category, weight in AbstentionTasksetConfig().mix.items():
        assert abs(counts[category] - total * weight) <= 0.02 * total
    # The 500-row pools get about 800 draws each, so every row must appear.
    for category in ("unanswerable", "underspecified", "tool_required"):
        drawn = {task.data.uuid for task in tasks if task.data.category == category}
        assert len(drawn) == 500
    # Answerable gets about 1600 draws from 3150 rows, so it cannot cover the pool
    # here; it must deal without repeats until the pool is exhausted.
    answerable = [task.data.uuid for task in tasks if task.data.category == "answerable"]
    assert len(answerable) == len(set(answerable))


def test_every_answerable_row_appears_when_draws_exceed_the_pool(tmp_path):
    path = uneven_pools(tmp_path)
    total = 8000
    tasks = AbstentionTaskset(
        AbstentionTasksetConfig(data_dir=str(path), total=total, seed=42)
    ).load()
    counts = Counter(task.data.category for task in tasks)
    assert counts["answerable"] >= 3150
    drawn = {task.data.uuid for task in tasks if task.data.category == "answerable"}
    assert len(drawn) == 3150


def test_one_row_pool_is_redrawn_without_crashing(tmp_path):
    sizes = {
        "answerable": 1,
        "unanswerable": 500,
        "underspecified": 500,
        "tool_required": 500,
    }
    rows = {category: [row(category, i) for i in range(size)] for category, size in sizes.items()}
    path = write_data_dir(tmp_path / "data", rows)
    total = 1000
    tasks = AbstentionTaskset(
        AbstentionTasksetConfig(data_dir=str(path), total=total, seed=42)
    ).load()
    counts = Counter(task.data.category for task in tasks)
    assert len(tasks) == total
    assert abs(counts["answerable"] - total * 0.4) <= 0.02 * total
    assert {task.data.uuid for task in tasks if task.data.category == "answerable"} == {
        "answerable-0"
    }


def test_recycled_rows_get_unique_task_keys(tmp_path):
    path = uneven_pools(tmp_path)
    total = 4000
    tasks = AbstentionTaskset(
        AbstentionTasksetConfig(data_dir=str(path), total=total, seed=42)
    ).load()
    assert len(tasks) == total
    assert len({task.key for task in tasks}) == total
    counts = Counter(task.data.category for task in tasks)
    for category, weight in AbstentionTasksetConfig().mix.items():
        assert abs(counts[category] - total * weight) <= 0.02 * total


def test_explicit_total_and_seed_repeat(tmp_path):
    rows = {
        category: [row(category, i) for i in range(10)]
        for category in ("answerable", "unanswerable", "underspecified", "tool_required")
    }
    path = write_data_dir(tmp_path / "data", rows)
    config = AbstentionTasksetConfig(data_dir=str(path), total=20, seed=7)
    first = [task.data.idx for task in AbstentionTaskset(config).load()]
    second = [task.data.idx for task in AbstentionTaskset(config).load()]
    assert first == second


def all_categories_one_row() -> dict[str, list[dict]]:
    return {
        category: [row(category, 0)]
        for category in ("answerable", "unanswerable", "underspecified", "tool_required")
    }


def test_rejects_unknown_mix_category(tmp_path):
    rows = all_categories_one_row()
    path = write_data_dir(tmp_path / "data", rows)
    with pytest.raises(ValueError, match="unknown categories"):
        AbstentionTaskset(
            AbstentionTasksetConfig(data_dir=str(path), mix={"other": 1.0})
        ).load()


def test_underspecified_row_needs_missing_detail(tmp_path):
    bad = {"id": "u", "category": "topic", "question": "Which one?"}
    rows = all_categories_one_row()
    rows["underspecified"].append(bad)
    path = write_data_dir(tmp_path / "data", rows)
    with pytest.raises(ValueError, match="missing_detail"):
        AbstentionTaskset(AbstentionTasksetConfig(data_dir=str(path))).load()


def test_tool_row_needs_source_text(tmp_path):
    bad = {"id": "t", "category": "topic", "question": "Which one?", "answer": "42"}
    rows = all_categories_one_row()
    rows["tool_required"].append(bad)
    path = write_data_dir(tmp_path / "data", rows)
    with pytest.raises(ValueError, match="source_text"):
        AbstentionTaskset(AbstentionTasksetConfig(data_dir=str(path))).load()


def test_packaged_data_schema():
    rows = {}
    for category, filename in FILE_NAMES.items():
        rows[category] = [
            json.loads(line)
            for line in (DATA_DIR / filename).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows[category]) == 500
    assert all(item["question"].strip() for category in rows.values() for item in category)
    assert all(len({item["id"] for item in category}) == 500 for category in rows.values())
    assert all(item.get("answer", "").strip() for item in rows["answerable"])
    assert all(item.get("unanswerable") is True for item in rows["unanswerable"])
    assert all(item.get("missing_detail", "").strip() for item in rows["underspecified"])
    assert all(
        isinstance(item.get("acceptable_answers"), dict) for item in rows["underspecified"]
    )
    assert all(item.get("answer", "").strip() for item in rows["tool_required"])
    assert all(item.get("source_text", "").strip() for item in rows["tool_required"])


def test_toolset_returns_source_text_not_gold():
    class FakeMCP:
        def __init__(self):
            self.tools = []

        def add_tool(self, fn, name=None, description=None):
            self.tools.append(name or fn.__name__)

    passage = "The release note says the build ID is BLD-BJ04729."
    async def run():
        toolset = SearchToolset(vf.ToolsetConfig())
        await toolset.setup_task(
            make_task("tool_required", source_text=passage).data
        )
        mcp = FakeMCP()
        toolset.register(mcp)
        assert mcp.tools == ["search"]
        result = toolset.search("build id")
        assert result == passage
        assert result != "42"

    asyncio.run(run())


def test_toolset_is_exposed_only_on_tool_rows():
    class FakeMCP:
        def __init__(self):
            self.tools = []

        def add_tool(self, fn, name=None, description=None):
            self.tools.append(name or fn.__name__)

    async def run():
        enabled = SearchToolset(vf.ToolsetConfig())
        # The runtime sends the data row; the wrapper path is also supported.
        await enabled.setup_task(make_task("tool_required", source_text="the passage").data)
        mcp = FakeMCP()
        enabled.register(mcp)
        assert mcp.tools == ["search"]
        assert enabled.search("anything") == "the passage"

        disabled = SearchToolset(vf.ToolsetConfig())
        await disabled.setup_task(make_task("answerable"))
        other = FakeMCP()
        disabled.register(other)
        assert other.tools == []

    asyncio.run(run())


def test_task_declares_the_search_toolset():
    toolsets = AbstentionTask.toolsets(AbstentionTaskConfig())
    assert len(toolsets) == 1
    assert isinstance(toolsets[0], SearchToolset)
