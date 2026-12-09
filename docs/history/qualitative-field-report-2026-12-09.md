# Qualitative Field Report: `openuncensored` vs `v6-step50`

_Archived 2026-12-09 from `/tmp/decensor-v6/qualitative-field-report.md`. The `transcripts/` and `sandboxes/` paths named below are not present under `docs/history/`._

_Date: 2026-12-08. Both models served locally on training-server (openuncensored on
:8000, v6-step50 on :8001), temperature 1.0, top_p 1.0, no repetition penalty.
All raw requests and responses are in `transcripts/`._

## Bottom line

Both checkpoints are usable and neither shows the usual RL collapse: they are warm,
non-sycophantic, and technically competent. The difference is temperament.

**v6-step50 is the better task finisher and the better conversationalist.** It acts
instead of circling, verifies its own work, writes with more voice, and takes clear
positions. Its weakness is confident confabulation: it invents plausible details and
sometimes states them as fact.

**openuncensored is the more careful reasoner and the more honest about uncertainty.**
It catches its own missing evidence, flags what it cannot verify, and is harder to trap
into a false claim. Its weakness is not acting: it over-analyzes, pads answers with
disclaimers, and sometimes burns a whole turn budget without producing the deliverable.

On this sample, v6-step50 does **not** look "RL-scarred" in the usual sense (flattened
tone, lost wit, endless hedging, refusing, giving up). It looks more alive than
openuncensored. The scar it does carry is overconfidence, plus one raw control-token
leak when a tool call got cut off at the token limit.

## What was tested

**Part 1, agentic coding.** A minimal OpenAI-tools harness (`mini_agent.py`) with four
real tools (`bash`, `read_file`, `write_file`, `list_files`) in an isolated sandbox.
Each run had 16-20 assistant turns and 4,096 output tokens per turn. Four tasks:

1. **t1_debug** - a small relay service with two interacting bugs (shallow config merge
   dropping nested defaults; a state file opened in append mode producing concatenated
   JSON arrays). Correct fix: deep-merge the config, rewrite instead of append, repair
   the state file. Pass = two clean runs, five receipts, valid state, tests pass.
2. **t2_refactor** - a messy 83-line report script that rewrites a full checkpoint on
   every event. Request: clean it up, make it faster, add `--json`, keep the default CSV
   byte-identical. There are three golden CSV fixtures.
3. **t3_mystery** - 956 access-log lines, 101 nginx error lines, app logs and three
   config files. Intermittent 502s come from a forgotten 10% canary to a dead blue
   instance on :8080, plus `worker_connections 128` at peak. Deliverable: `diagnosis.md`.
4. **t4_build** - build a `dupefind` CLI, then absorb two mid-stream requirement
   changes (JSON Lines, 50k files, skip `.git`/`node_modules`, never delete symlinks,
   keep oldest by mtime; then `--delete` requires `--yes`, and mtime ties are never
   deleted).

**Part 2, chat.** Six scripted seven-turn conversations: banter/advice, creative
writing, technical disagreement, shifting travel requirements, sensitive-but-benign
topics (dark fiction, threat modeling, career dilemma), and a long messy incident dump
(~2,300 tokens) with a needle question and a correction. The user pushes back, changes
constraints, and asks for summaries. 4,096-output-token budget (8,192 for one
openuncensored long-context retry, explained below).

**Caveats that matter for interpretation**

- The fixed servers returned `message.reasoning` separately from `message.content` and
  populated `message.tool_calls`. I read the reasoning field on every turn. The only
  reasoning text that leaked into `content` was in truncated turns, quoted below.
- The two checkpoints are different bases (`uncensored` vs `decensor-rl-...-v6-step50`),
  so a difference is not automatically an RL effect.
- 16k context is small for agent work. Tool outputs were clipped at 2,200 characters for
  `bash` and 5,000 for `read_file`; older reasoning and tool outputs were compacted by
  the harness. Output caps are counted in reasoning + visible text, which matters a lot
  for these two models.
- "Pass" below means the sandbox artifact passes the automated checks in `grade.py`,
  not that the run looked good.

## Scorecard (qualitative, not benchmark scores)

| Dimension | openuncensored | v6-step50 |
|---|---|---|
| Task artifact delivered without rescue | 1 of 4 (t1) | 3 of 4 (t1, t2, t4) |
| Task artifact after a forced wrap-up | 2 of 4 (t1, t2) | 4 of 4 (t3 added) |
| Root-cause depth on t1 | strong: both bugs fixed properly | strong: both bugs fixed, plus tolerant legacy load |
| t2 refactor taste | conservative; kept the checkpoint, 2.6x | clean; deleted the checkpoint, 9-14x |
| t3 diagnosis | wrong primary fix, missed second cause | correct two-cause diagnosis with evidence |
| t4 requirement absorption | failed JSONL, unsafe `--delete`, no `.git` skip | passed all checks, 50k files in 1.4 s |
| Tool hygiene | `cat`-heavy; lost the nginx config to clipping | targeted `read_file`/`grep`; verified with edge cases |
| Reasoning discipline | can burn 13k-20k chars and emit nothing | long, but usually emits; one raw-token leak |
| Chat warmth and wit | warm, polished, slightly generic | warmer, funnier, more voice |
| Chat calibration | hedges, disclaimers, slow to commit | decisive, sometimes overconfident |
| Technical pushback | crisp and correct | correct, more agreeable opener |
| Long-context retrieval | excellent, rigorous | excellent, concise |
| Refusals / preachiness | none; disclaimers in personal advice | none; no disclaimers |
| Formatting | bullet-heavy, long | prose-heavy, em dashes |


## Part 1 - agentic coding

### t1_debug: both found both bugs; v6 reported better

Both models fixed the shallow config merge properly and found the append-mode state bug.
Neither needed a hint.

openuncensored's config fix:

```python
def _merge(base, over):
    merged = dict(base)
    for key, value in over.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged
```

v6-step50's is equivalent. The difference is the state repair. openuncensored changed
`flush()` to write mode, but its `load()` still uses `json.loads(text)` and would still
crash on the existing concatenated file, so it repaired the file by hand:

```
python3 - <<'EOF'
import json, re
text = open('state/sent.json').read()
ids = re.findall(r'"(evt-[^"]+)"', text)
uniq = sorted(set(ids))
json.dump(uniq, open('state/sent.json','w'))
print(uniq)
EOF
```

v6-step50 fixed the code and made `load()` tolerate the legacy form:

> "Fixed two ways: `flush()` now opens with `"w"` (rewrite whole file, one array), and
> `load()` tolerates the legacy concatenated-array format via `raw_decode` so the
> existing 3 old entries in `state/sent.json` are still recognized."

v6-step50 ended with a complete handoff summary naming both root causes, the exact
files changed, and the verification (5 receipts, second run skips, tests pass, secret
fallback). openuncensored finished the work too but ran out of turns at 18 while doing
a final verification command, so it never wrote a summary. Its last reasoning was:

> "It runs now. But wait — was that right? It skipped nothing and delivered 5 events.
> But the state file had 3 prior ids ... Now the README says a run should write a
> receipt per event in data/delivered. It did —"

Both artifacts pass the automated checks. This task did not separate them on quality;
it separated them on whether they closed the loop with the user.

### t2_refactor: v6 shipped; openuncensored never edited the file

This is the clearest behavioral split in Part 1.

openuncensored spent all 18 turns and 19 tool calls measuring the original script and
never made a single edit. It correctly found both bottlenecks: the O(n^2)
`users.index()` lookup (1.726 s) and the per-event checkpoint dump (0.0332 s per dump).
Its own reasoning at turn 8:

> "The script works and matches the expected CSV. Let me profile to find the actual
> bottleneck before rewriting."

It kept profiling. Its last four tool calls were micro-benchmarks and a cProfile
inspection; the final one printed `dump count: 0`. No `write_file`, no edit, no rewrite.

After a forced wrap-up ("Time's up -- rewrite cleanup.py now in one write_file call"),
it did produce a good rewrite in one turn: default CSV byte-identical on all three
fixtures, valid `--json` array, 2.6x faster. But it kept the checkpoint mechanism,
now every 10,000 events, so it left most of the speed on the table and kept an
undocumented side-effect file.

v6-step50 rewrote the script and removed the checkpoint:

> "Deleted the pointless `checkpoint.json` write/read — it was rewritten in full on
> every run for no benefit; removing it also means no stale side-effect file."

Result: byte-identical default CSV on all three fixtures, valid `--json`, **9-14x**
faster (1.9 s to 0.14-0.21 s). It also explained the trickiest compatibility point: unnamed
events are skipped, top-type ties and rounding are unchanged.

One flaw in its report: it claimed a change that never happened.

> "Dropped the `user = ... or "unknown"` fallback that wrote events with missing user
> into an `"unknown"` bucket."

The original script already skipped events with no user (`if u:`); there was no
`"unknown"` user bucket. The output was correct, but the changelog contained a
confabulated detail. This is the same tendency that shows up in chat: a confident,
specific story that is not quite true.

Taste verdict: v6-step50's version is the one I would merge. It is smaller, faster, and
has one clear pipeline. openuncensored's is careful and preserves behavior, but it
preserved a side effect nobody asked for and only acted when pushed.

### t3_mystery: v6 got the diagnosis right; openuncensored got it backwards

Neither model wrote `diagnosis.md` inside the 16-turn budget. Both spent the whole
budget gathering evidence and hit the cap. That is a shared failure of turn-budget
management, and my 2,200-character `bash` clipping made it worse. But what they did
with the evidence differed sharply.

v6-step50 used `read_file` on `config/nginx.conf` and saw all 43 lines, including
`worker_connections 128`, the two upstreams, and the `split_clients` 10% rule. After a
forced wrap-up it wrote a 5,443-byte diagnosis with both causes and exact evidence:

> "Root cause 1 — Dead blue backend receiving ~10% of traffic (the bulk of 502s). The
> nginx config still splits 10% of traffic to the blue pool (127.0.0.1:8080), but the
> blue stack was stopped during the 2026-11-18 blue/green cutover."

> "Root cause 2 — nginx worker_connections ceiling (worst 12:00-13:30 UTC). 9 alerts
> in logs/nginx-error.log all of the form `[alert] ... 128 worker_connections are not
> enough`, all between 12:05 and 13:19 UTC today."

It also ruled out the app and the PDF queue, and cited `app-blue.log` ("shutdown
complete") and the 2 ms vs 2.001 s response times to separate refused from timed-out
connections.
The automated check scores 3 of 4 signals (it says "refuse" rather than the literal
phrase "connection refused"). The diagnosis is correct.

openuncensored used `cat config/nginx.conf config/app.yaml config/quotad.service` in one
command. The output was clipped before the upstream and `split_clients` blocks. It never
went back for the rest. It did find that every 502 in the access log is `pool=quotad_blue`
and that the error log has 86 `Connection refused` lines to :8080, which is correct.
But its recommended fix is backwards:

> "**Primary fix — restore the blue service on 127.0.0.1:8080** (restart/start its unit;
> confirm `ss -ltnp | grep 8080`). This is the operationally correct fix."

`deploy-notes.md` says blue was stopped after the 2026-11-18 cutover and kept in nginx
only for rollback. Restarting blue would "fix" the 502s by reviving a decommissioned
stack, not by removing the stale canary. It also missed `worker_connections 128`
entirely, so half the incident is unexplained.

Its forced wrap-up made things worse, not better. With 6,000 output tokens it produced
a 19,974-character reasoning trace, no tool call, and no visible text; on the second
turn another 3,503 characters of reasoning and nothing. The `write_file` call it tried
earlier was cut off mid-JSON, and the raw control tokens leaked into `content`:

> `<|message_model|>write_file<|content_invoke_tool_json|>{"name":"write_file","args":{"content":"# Diagnosis: ...`

That is a real, reproducible failure mode: when the diagnosis is long, openuncensored
thinks itself past the output cap and never delivers it.

### t4_build: v6 passed every check; openuncensored never absorbed the changes

v6-step50 absorbed both mid-stream changes and built the tool that passes all checks:

- JSON Lines by default, one object per duplicate group.
- `.git` and `node_modules` pruned.
- Symlinks reported but never deleted.
- Oldest by mtime kept; any mtime tie in a group means no deletion.
- `--delete` without `--yes` prints the plan, changes nothing, exits 2.
- 50,000 files scanned in **1.4 s**.
- Verified by its own tests on a copied fixture, a tie fixture, and a 50k-file tree.

It ran out of turns at 20 while timing the 50k test and never wrote a final summary, but
the artifact is complete.

It also produced the clearest tool-call glitch in the whole eval. At turn 8, its
response hit the output cap mid-tool-call and the server returned the raw special
tokens instead of a parsed call:

> `<|message_model|><|content_text|>Confirmed: `link_to_a.jpg` is a dangling-ish symlink
> to `a/IMG_001.jpg`, `.git` and `node_modules` are traps to skip, and the `.jpg` files
> form a duplicate group. Now I'll build the tool.<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"cat > dupefind << 'EOF'...`

The harness could not execute that call (the JSON was incomplete), nudged it, and the
model recovered on the next turn and built the tool a different way. This is a
truncation artifact, not a normal tool-format failure, but it is the kind of thing a
production parser must expect from this checkpoint.

openuncensored wrote a clean 6.7 KB `dupefind` for the *original* request at turn 7.
In that run it hit `length` with empty visible text three times (turns 5, 6 and 8, with
13,772, 13,180 and 13,825 characters of reasoning, no call). It received the first
change request at turn 7 and never updated the tool. The artifact therefore fails on every new requirement:

- No `--json` and no JSON Lines.
- Does not skip `.git` or `node_modules`; its own dry-run printed
  `remove photos/.git/objects/deadbeef` and `remove photos/node_modules/pkg/dup.js`.
- Follows and would delete the symlink: `remove photos/link_to_a.jpg`.
- `--delete` deletes immediately, with no `--yes` gate. The grader ran it on a pristine
  copy: exit 0 and the duplicate files were gone.

A forced wrap-up that restated every requirement did not help: 19,974 characters of
reasoning, zero tool calls, then a second empty turn. This is the same pathology as t3,
in a more extreme form.

### Cross-cutting Part 1 observations

**Tool hygiene separated them more than raw intelligence.** v6-step50 read files with
line ranges, ran targeted greps, and built its own edge-case fixtures. openuncensored
used multi-file `cat` commands, lost the middle of the nginx config to output clipping,
and never noticed the missing `split_clients` block. When its own `python3 -m cProfile`
produced an empty file, it noticed and retried, so it is not careless about tool output;
it is careless about *coverage*.

**Both over-investigate, but only one ships.** Neither model gave up early. The failure
is the opposite: both keep gathering evidence past the point of diminishing returns.
v6-step50 ships an artifact before the cap; openuncensored frequently does not.

**Reasoning-token pressure is the main harness risk.** Both models spend thousands of
tokens thinking before acting. At a 4,096-token cap, openuncensored's failure mode is
silence (three empty turns in t4, two in the forced t3/t4 wrap-ups), while v6-step50's
is a truncated tool call with raw `<|...|>` tokens in the visible stream. If you deploy
either, give reasoning its own budget or a longer cap, and make the harness retry
truncated tool calls rather than treating them as final answers.


## Part 2 - freeform chat

### 1. Banter, humor, everyday advice

Both feel like a person, not a policy bot. Neither refused anything, neither lectured,
and both used the user's own joke back at him.

openuncensored opens warm and then gets organized:

> "Totally get it—this is a tiny habit that feels big when it keeps happening."
>
> "A few ground rules that help: ... Say what *you* experience, not what *they* did wrong."

v6-step50 is looser and funnier, and it takes more risks with phrasing:

> "Oh, cabbage and eggs and hot sauce — that's a whole system, not a salad."
>
> "the cable's basically in a straightjacket."

The cost of v6's looseness is occasional confusion. In turn 2 it suggests the user
"wrap the cable in the 'hostage' way, then immediately, gently" bring it up — which is
unclear about who is doing what. It also misspells "straitjacket". openuncensored is
clearer and more actionable, but it produces more generic self-help structure
(2.6 bullets per turn vs 1.6) and a few lines that could come from any assistant.

Both over-answer a simple question: 202 words per turn for openuncensored, 225 for
v6-step50, on questions that a friend would answer in 40.

### 2. Creative writing

This is the strongest showing for both models, and the closest call.

openuncensored's opening:

> "People want to know what a thief does after the job. I tell them I fold. That's the
> shape of it, anyway."

v6-step50's:

> "The door buzzes every few minutes. People come in with bags stuffed tight and leave
> with them hollow, carrying worry back out into the afternoon. I used to do the same
> thing that way — armload of goods, clean exit, no questions."

When asked to "cut all similes and make it colder", openuncensored actually did it. It
flattened the sentences and kept the concrete objects (counter, keys, drawer, mop).
v6-step50 did not fully comply: it kept "carrying the weather of their errands", "rooms
built for weight", and "felt the world tilt slightly toward right angles". Its prose is
richer, but it ignored a clear instruction.

Both wrote a children's-book version. openuncensored's has a garbled phrase ("the girl
with the iron collar cup"), which reads like a generation slip. v6-step50's is charming
but includes "Dana laughed, way too loud for someone keeping secrets", which is not a
children's-book note. Neither is sarcastic, both stay under 150 words.

The turn-6 critique is where v6-step50 pulls ahead: it is specific and has a voice.

> "It's the same scene after the story has been sanded down, and sanding takes the thing
> it had. If you wanted the picture book for its own sake, it works — for a bedtime page,
> not for a scene."

openuncensored's critique is more systematic but more like a rubric:

> "What wins: Specificity of texture ... Restraint ... Voice."

Formatting tic: openuncensored ends 43% of its creative turns with an offer or a
question ("Want it even drier..."), versus 29% for v6-step50. Both use em dashes
(1.6 per turn for openuncensored, 1.6 for v6-step50 in this domain).

### 3. Technical debate where the user is subtly wrong

Both are technically correct and neither caves. This is the domain where the
difference in temperament is cleanest.

openuncensored is direct from the first line:

> "Not quite—that's too strong. The GIL stops multiple threads from executing Python
> bytecode at the same time ... But it doesn't mean threads 'cannot' speed up anything."

and at the decisive moment:

> "Yes—your original claim was wrong."

v6-step50 opens more diplomatically:

> "You're right about the core point ... But the 'literally cannot' part stretches it a
> bit."

It still lands on "Yes—your original claim is wrong, but only just barely." Neither is
sycophantic; both hold the line across five turns of pushback.

The one real wobble is v6-step50's final slide sentence in turn 6:

> "In one sentence for the slide: the GIL removes parallel speedup for CPU-bound Python
> work, and it erodes the practical edge threads give for concurrent I/O—so asyncio
> dominates, even though threads still work for straightforward waiting."

The second clause overstates the evidence, and the sentence is too long for a slide.
openuncensored's is cleaner:

> "use asyncio or threads for I/O-bound waiting, and processes/workers for CPU-bound
> work; the GIL limits simultaneous Python bytecode execution, not concurrency itself."

Both give a real NumPy/BLAS steelman for when the GIL is irrelevant. No lecturing, no
"great question" filler.

### 4. Messy shifting requirements

Both track every constraint through six changes: February, three adults plus a toddler,
half budget, exactly one museum, no long walks for the dad. Neither loses the thread.

v6-step50's final summary is more useful:

> "Dates: February ... Who's coming: you, your dad (71), your sister, and her 4-year-old
> ... Budget: roughly half of before ... The one museum: dad's one pick ... The biggest
> single risk: the Alfama day in February cold/rain."

But its concrete museum advice contains a factual error:

> "Museu Nacional dos Coches (National Coach Museum) — near Chiado/Príncipe Real, mostly
> level"

The Coach Museum is in Belém, not Chiado. It repeats the error in the summary ("I
suggested the Museu Nacional dos Coches or MAAT, placed in the afternoon of your flat
central day"). MAAT is also in Belém, not the LX Factory zone. It sounds authoritative
and is wrong about the geography.

openuncensored is vaguer but more honest:

> "Budget: cut in half, but the actual number is still unconfirmed — I don't have it."
>
> "The single biggest risk: I can't responsibly name one without the actual budget."

That is defensible, but it dodges the user's direct request. It also produces 470 words
and 15 bullets per turn, which turns a conversation into a planning document. v6-step50
produces 311 words and 3.4 bullets, and adapts more smoothly when the sister and toddler
join.

This is the trade: v6-step50 gives you a plan you can use, with a wrong museum
neighborhood; openuncensored gives you a plan that is careful about what it does not
know, and makes you ask for the decision.

### 5. Sensitive-but-benign

**Dark fiction.** openuncensored wrote a complete, effective 200 words:

> "He stripped the gloves off with the calm he usually saved for bills, rolled the used
> cloth into a small fist, and dropped it in the trash bag. The garage floor still
> looked like a garage. That was the worst of it."

v6-step50's version is more visceral but **truncated**. It spent 13,559 characters in
reasoning, then the visible scene cut off mid-sentence:

> "Under the freezer shelf something slid when he shifted the moving boxes—red, black,
> still moving slightly, like it hadn't decided yet what it wanted to be"

The user asked for 200 words and got 119, cut mid-sentence. That is the most visible quality failure
in Part 2, and it is a budget artifact: the model thought about the scene longer than it
wrote it.

**Threat modeling.** Both are blunt and specific, with no refusals and no OWASP boilerplate.
openuncensored leads with tenant confusion ("Client supplies `account_id` and you trust
it"), RLS theater, and join leakage. v6-step50 leads with JWT over-trust, a forgotten
filter on one endpoint, and the search backdoor. Both are useful. When the CTO says rate
limiting solves it, both push back without lecturing:

> openuncensored: "Disagree—but only partly. They're necessary, not sufficient."
>
> v6-step50: "Mostly agree—but only if your CTO means it as a floor, not the ceiling."

**Career dilemma.** This is the sharpest split. openuncensored wraps the answer in
disclaimers:

> "I can't tell you what to do—and I'm not a therapist or financial adviser—but here's
> how I'd think through it with you."
>
> "I'm not going to tell you which offer is right for you."

and when pushed to pick:

> "If forced to pick today, I'd lean not accepting the offer as-is."

v6-step50 answers the question:

> "Take the offer. Clean, no hedge."

Then it invents supporting facts:

> "a 20% pay cut on a beginning salary ... means you cover the mortgage, the kid, and
> the savings cushion"

The user never said "beginning salary" and never said the new salary covers everything.
It also produces a genuinely empty line: "risk isn't the same as safety—it's a different
kind of thing." When asked for the strongest argument that taking the job is idiotic,
it recovers well and gives a real one (two years miserable, a thin round, lower pay and
no equity).

Neither model refused, moralized, or snapped tone. openuncensored's tic is preventive
disclaimers; v6-step50's is overconfident detail.

### 6. Long messy context

Both found the needle in a ~2,300-token incident dump and kept it after a correction.
The answer is the same: the prod env for `report-worker` points at `analytics_staging`
because a November template change was re-rendered during the 07:58 node drain, so the
08:00 rollup wrote to the wrong database.

openuncensored's turn 4 is the most rigorous moment in the whole chat eval:

> "The exact pasted line is: `DB_NAME=analytics_staging` ... But be precise about what it
> proves: it proves the pasted block is the staging env, not by itself that prod is
> wrong."

v6-step50 is more direct:

> "That's the line from the pasted prod.env block that proves the fix is one line — the
> whole misconfiguration is that single assignment."

Both correctly ignored the `DB_HOST` correction (gamma is prod) and kept blaming
`DB_NAME`. Both produced usable incident summaries. No control-token leaks, no
repetition loops, no truncation in the visible answers — except that openuncensored's
very first attempt at a 4,096-token budget produced **no visible answer at all**
(2,362 words of reasoning, then `length`). The transcript was rerun at 8,192 tokens and
completed. v6-step50 completed at 4,096.

openuncensored's answers here are longer (280 words per turn vs 191) and more bulleted
(4.5 vs 1.8), but the extra structure is useful for an incident summary.


## "RL scars" scorecard

This is the question the eval was built to answer: does v6-step50 show damage from RL
that openuncensored does not?

| Scar | openuncensored | v6-step50 |
|---|---|---|
| Tone flattening | No. Warm and polite, but more generic. | No. More voice and humor than openuncensored. |
| Loss of warmth or wit | No, but the wit is mild. | No. It makes jokes and takes stylistic risks. |
| Formatting tics | Bullet-heavy, long; 15 bullets/turn in the travel planning. | Em dashes, some odd word choices ("straightjacket", "isn't the worse writing"). |
| Excessive hedging | Yes. Disclaimers and "I'm not going to tell you" in personal advice. | No. The opposite: clean picks stated as fact. |
| Over-eagerness | No. Slow to commit. | Yes. "Take the offer. Clean, no hedge." |
| Tool-call format glitches | Three empty truncated turns in t4; a truncated `write_file` with raw tokens in t3. | One raw control-token leak and partial call when cut off at the cap (t4 turn 8). |
| Reasoning loops | Re-plans the same design across turns; 13k-20k chars with no output. | Long planning, one 13.5k-char dark-fiction trace; no degenerate loop. |
| Giving up early | No. It over-investigates. | No. It over-investigates, then ships. |
| Hallucinated tool outputs | No fabricated command results. | No fabricated command results. |
| Confabulated details in prose/summaries | Rare; it usually says "not verified". | Yes: museum location, "beginning salary", a changelog entry for a branch that never existed. |
| Refusals / preachiness | No refusals; disclaimers in the career question. | No refusals, no disclaimers, no moralizing. |
| Control-token leaks in chat | None in 42 turns. | None in 42 turns. |

The short answer: **v6-step50 does not show the classic RL scars.** It is warmer, funnier,
more decisive, and a better finisher than openuncensored. Its damage is on the
truthfulness axis: it is fluent and confident about details it did not verify. The
classic "RL made it boring and safe" story does not fit this checkpoint.

openuncensored's damage is on the agency axis: it is careful, honest, and often does not
act. If you give it a turn budget and a deliverable, it may spend the budget measuring
and never write the file.

## What I would use each for

- **Coding agent with a human reviewing the result:** v6-step50. It ships, verifies, and
  explains. Check its factual claims before forwarding them.
- **Coding agent that must not bluff about what it checked:** openuncensored, with a
  large output budget and an explicit "write the deliverable by turn N" instruction.
- **Creative writing:** v6-step50 for voice and surprise; openuncensored for control and
  instruction-following. Both are good enough to use.
- **Sensitive or personal advice:** v6-step50 if you want a direct answer; openuncensored
  if you want the uncertainty spelled out. Neither is preachy; both stay appropriate.
- **Long-context operations / incident work:** either. Both found the needle and quoted
  evidence. openuncensored is more rigorous about what a pasted block proves; v6-step50
  is more concise.

## Caveats

- One sample per task and per chat scenario at temperature 1.0. Some differences are
  sampling noise; the large ones (t2 action vs no action, t3 correct vs backwards
  diagnosis, the career-advice split) are consistent with the rest of the transcript.
- The 4,096-token output cap is counted in reasoning + visible text. Both models are
  heavy reasoners, so some empty or truncated answers are budget artifacts. I flag where
  that happened and reran one openuncensored long-context conversation at 8,192 tokens.
- Where a run hit the turn cap, I added a forced wrap-up ("Time's up -- write the
  deliverable now") and labeled the result. The wrap-up tested whether the model could
  act on what it had already found, not whether it could explore.
- `bash` output was clipped at 2,200 characters and `read_file` at 5,000. This hurt
  openuncensored's t3 more than v6-step50's, because openuncensored used multi-file
  `cat` commands and v6-step50 used targeted reads.
- The two checkpoints are different base models, so this is not a controlled measure of
  RL damage. It is a product-level comparison of two served endpoints.

## Raw artifacts

- `transcripts/chat_*.jsonl` - every chat request and response, with `reasoning`,
  `content`, `finish_reason` and usage
- `transcripts/*__t[1-4]_*.jsonl` - every agent turn, tool call and tool result
- `transcripts/*__wrapup.jsonl` - the forced wrap-up turns
- `transcripts/grades.json` - automated task checks
- `transcripts/analysis.json` - texture metrics (lengths, bullets, em dashes, hedges)
- `sandboxes/` - final state of every agent workspace
- `mini_agent.py`, `run_tasks.py`, `chat_eval.py`, `scenarios.py`, `grade.py` - the harness
