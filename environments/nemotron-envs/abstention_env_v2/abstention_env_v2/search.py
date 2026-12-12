"""The per-task search tool.

``TaskData.skills`` cannot carry this tool: it installs SKILL.md folders, and the null
harness sets ``SUPPORTS_SKILLS = False``, so verifiers rejects a run that pairs them.
A per-task MCP Toolset is the supported route. The server receives its row through
``setup_task`` before ``register`` runs, so ``search`` is advertised only on
``tool_required`` rows. This is the same pattern as ``xiaomi-general``'s ``GeneralTools``.

``search`` returns the row's own ``source_text`` passage. It has no access to the row's
``answer`` field, so it cannot return the gold answer on its own.
"""

from __future__ import annotations

import verifiers.v1 as vf


class SearchToolset(vf.Toolset[vf.ToolsetConfig]):
    """Expose ``search(query)`` only while serving a ``tool_required`` row."""

    def __init__(self, config: vf.ToolsetConfig) -> None:
        super().__init__(config)
        self._enabled = False
        self._source_text = ""

    async def setup_task(self, task) -> None:
        # The state channel sends the TaskData row, not the Task wrapper. Accept both
        # so a direct Task.toolsets() caller behaves the same.
        data = getattr(task, "data", task)
        self._enabled = getattr(data, "category", "") == "tool_required"
        self._source_text = getattr(data, "source_text", "") or ""

    @vf.tool
    def search(self, query: str) -> str:
        """Search the reference corpus and return this row's own source passage."""
        if not self._enabled:
            raise RuntimeError("search is only available on tool_required rows")
        return self._source_text or "No results."

    def register(self, mcp) -> None:
        if self._enabled:
            super().register(mcp)


if __name__ == "__main__":
    SearchToolset.run()
