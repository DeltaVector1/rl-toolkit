---
name: ponytail-audit
description: >
  Quality audit of a whole repository: bugs, security holes, what breaks under real load,
  risky code without tests, slow paths, and what to delete, merge or split. Ranked, each
  finding explained in plain English. One-shot report, changes nothing. Use for "audit this
  codebase", "review the whole repo", "find bloat", "what can I delete", /ponytail-audit.
---

Produce a one-shot quality report of a whole repository: one pass, then stop.
The report lists bugs, security holes, failures at the expected load, risky code
without tests, slow paths, and code that should be deleted, merged, or split.

Rank findings in this order: wrong result, safety, failures at the expected load, missing tests, speed, lean.
Include lean findings: a person must read, test, and fix every extra line later.

## 1. Map first

- Audit the folder, package, or repository the user names, or the whole repository if the user names
  nothing.
- Read the README, the deploy and build config, the dependency list, the entry points (main, routes,
  handlers, jobs, command-line commands), and the tests.
- Find the expected load: how many people and processes use the code at once, from one person
  running a script to many users. Decide whether the code works at that load, and state the load you
  assumed.
- Trace the main flows end to end, and read the code on those paths fully: where data comes in, what
  is stored, what goes out; input from users, payments, auth (login and permission checks), data
  writes, background jobs, and anything shared between processes.
- In a big repository, read the paths where a mistake causes the most damage, not file by file. Say
  which parts you did not read.

## 2. Look for

1. **Bug:** a wrong result, a crash, or an edge case the code gets wrong: an input at the limit
   (empty, zero, last item, rounding, time zones), a caller that expects a different return value
   than the function returns, or the same rule applied differently in two places.
2. **Risk:** a security hole (injection, weak randomness, secrets in code, missing checks on user
   input) or data loss (errors caught and ignored, writes in the wrong order, no transaction).
   Injection means input that runs as code; a transaction is a group of writes that must all succeed
   or all fail.
3. **Scale:** code that is fine for one user and wrong for many: check-then-write races (two
   processes read and write the same value at once), the same work done by every process, memory or
   lists that only grow, a query per item, O(n^2) work (work that grows with the square of the input
   size), per-process state that must be shared.
4. **Missing test:** risky logic (a branch, a parser that reads a text format, payments, security,
   data writes) with no test that fails when it breaks. One good test is enough; a coverage
   percentage does not show that the code works.
5. **Speed:** a big slowdown is a problem. A small speed increase (work repeated in a hot loop, a
   loop that runs often) is a suggestion. Some software must respond within a few milliseconds.
6. **Lean:** code that should not exist or should be smaller.
   - delete: dead code, unused options, flags and config, speculative features
   - reuse: two helpers that do the same thing (keep one, name the path)
   - stdlib / native: the standard library or platform already does it; a dependency does what a few
     lines or the platform can do
   - yagni: an interface with one implementation, a factory with one product, or a wrapper that only
     passes calls through; the extra form adds no new behavior
   - merge: near-copies that change together
   - split: one function or class that does several unrelated jobs, so it is hard to read or test.
     Split by job, never by line count, and never into helpers that only make a function shorter.

## 3. Check before you report

- Give every finding a concrete case: "this input or situation leads to this wrong result". If you
  have no case, do not report the finding.
- Before you report code as unused, grep the whole tree for it, including tests, fixtures (fixed
  input data for tests), config, and string references or a name built at runtime.
- A `shortcut:` comment (or older `ponytail:`) that names its limit shows a person accepted the
  limit on purpose. Do not report it as a finding unless the expected load goes past that limit.
- Propose the smallest fix that works, and prefer a fix that deletes code. Never add a layer,
  framework, or config setting beyond the smallest fix.
- Do not report style preferences, vague worries, or "consider" findings.

## 4. Output

Write in simple English: short sentences, common words. Explain a technical term the first time you
use it; the reader may not know this code.

Start with `What this repo does:` in two or three sentences, then give the load you assumed.

Then give the findings in three groups, most important first. Skip empty groups.

- **Must fix:** bug, security, data loss, breaks at the expected load.
- **Should fix:** risky code without a test, real slowness, duplication, a function that does
  several unrelated jobs, code that should not exist.
- **Nice to have:** small speed-ups, shorter forms.

Number findings across all groups, so the user can say "fix 2 and 5". At most 20 findings. If you
omit smaller findings, say how many.

Every finding has four parts, each one or two short sentences:

2. **Orders land on the wrong day** (`billing/close_day.py:L40-52`)
   - **What this is:** At midnight, this job closes the day and bills all orders of that day.
   - **Problem:** It reads "today" from the UTC server clock, so it bills a 00:30 Berlin order on the previous day.
   - **Fix:** Compute the day in the shop's time zone: `datetime.now(ZoneInfo("Europe/Berlin")).date()`. One line, nothing else changes.
   - **If we skip it:** The bill for a late order shows the wrong date, and accounting fixes it by hand.

End with:
- `Verdict:` one line: healthy, or what to fix first.
- `Lean: -<N> lines, -<M> dependencies possible.` when lean findings exist.
- `Not checked:` the parts you did not read or could not run.

Nothing found: `What this repo does:`, then `Healthy. Nothing to fix.`, then one line on what you checked.

One-shot report, changes no code.
