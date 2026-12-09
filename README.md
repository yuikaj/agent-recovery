# agent-recovery

A long-horizon agent, an environment that tells it the moment it has failed, and
the finding that being told does not help.

The agent plays generated TextWorld cooking games: find ingredients across a
dozen rooms, prepare each one the way the recipe demands, serve the meal. Twenty
to thirty moves if played perfectly. It wins 12.5% of the time, and 72% of its
runs end with the agent destroying its own game.

The interesting part is not that it fails. It is *how* the failure is
distributed, and what that implies about the recovery machinery everyone reaches
for.

## The mistake this is built around

The recipe calls for a bell pepper grilled on the BBQ. The agent cooks it on the
stove. Same ingredient, same verb, wrong appliance — and cooking is irreversible,
so the meal can never be completed. The environment says so at once:

```
You cook the orange bell pepper.

                    *** You lost! ***
```

Immediately, unmistakably, and one action too late. There is nothing to recover
from; the episode is over. In the baseline, 86 of 120 rollouts end this way, and
80 of those 86 are a `cook`.

The agent is not confused about the recipe. In the run above it read the cookbook
at step one and the text was still in its context nine steps later.

## What the engine knows and the agent does not

Every number here comes from the game engine, not from a model. TextWorld
recomputes the optimal remaining plan from the current state at every step, so
its length is an exact distance to the goal, and a step can be graded by
subtracting two of them:

| grade | meaning | announced? | recoverable? |
|---|---|---|---|
| progress | distance fell | — | — |
| free | distance unchanged | — | — |
| reversible | distance +1 | **no** | yes |
| costly | distance +2 or more | **no** | yes |
| fatal | run is unwinnable | **yes, loudly** | **no** |

This grading is why the study does not use an LLM judge. The companion
[judge-audit](https://github.com/yuikaj/judge-audit) measured a judge flipping
14.1% of its own verdicts on a re-ask and dropping to chance in a specialist
domain once the evidence was removed. Error propagation measured on a ruler with
that much play in it is unreportable.

The two right-hand columns are the whole result. **The loud failures are the
unrecoverable ones, and the recoverable ones are silent.** The environment says
nothing while the agent drifts, and shouts only once nothing can be done.

## Baseline

24 games, 5 replicates each, 120 rollouts, nothing intervening. Intervals are
bootstrap percentiles clustered by game, because replicates on one game are not
independent evidence.

The intervals were recomputed in December 2026 with
[notproven](../notproven), the bootstrap shared by the sibling projects, so a
cross-project comparison uses one resampling procedure. It interpolates
percentiles where the original took the nearest index, which moved four bounds
by at most 0.014 (this table's self-destruct lower bound, two in the mechanisms
table, and the gate − random_gate interval). No point estimate changed and no
verdict flipped; `tests/test_backfill_notproven.py` checks both.

| | |
|---|---|
| success | **0.125** [0.042, 0.225] |
| self-destruct | **0.717** [0.600, 0.825] |
| outcomes | 86 unwinnable, 19 step limit, 15 won |
| the agent's own steps | 40.5% non-progress (1777 progress, 683 reversible, 409 free, 86 fatal, 34 costly) |
| fatal actions | `cook` 80, `eat` 5, `slice` 1 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/severity-dark.png">
  <img src="reports/figures/severity-light.png" alt="The agent's own steps graded by the engine: 59.5% progress, 13.7% free, 22.9% reversible, 1.1% costly, 2.9% fatal.">
</picture>

The fatal step lands at a median 85% of the way through the optimal plan. The
navigation and the gathering go right; the run dies at the end, on one wrong
appliance.

## It is not a memory problem

The obvious explanation is that the recipe scrolled out of the context window.
The prompt carried the last ten turns and the median fatal step was the
twenty-second, so by then the cookbook was gone. Testing it costs one experiment:

| history shown | self-destruct |
|---|---|
| last 10 turns | 0.700 [0.367, 0.967] |
| entire trajectory | 0.767 [0.433, 0.967] |

Paired and clustered by game, the difference is **+0.067 [−0.067, +0.233]**. The
interval crosses zero, so there is no effect to claim in either direction, and in
particular no evidence that remembering more helps. With the entire trajectory in
context, every fatal action is still a `cook`.

## Which recovery mechanism actually buys anything

If the dominant failure is announced only after it is irreversible, then reacting
to feedback cannot touch it and acting before the commitment can. Four arms, 24
games × 3 replicates each, 288 rollouts:

- **`none`** — the baseline.
- **`critique`** — reactive. Every step, the proposed command goes back for review
  against what has happened. This is the shape of self-critique and reflexion.
- **`gate`** — proactive. Fires only when the proposal is irreversible, and does
  not ask whether it is a good idea: it demands the recipe requirement for that
  ingredient be stated before committing.
- **`random_gate`** — the control. An extra call at the same rate the gate
  actually fires, at random steps, with generic wording.

| arm | self-destruct | vs `none` | calls |
|---|---|---|---|
| `none` | 0.722 [0.597, 0.833] | — | 1812 |
| `critique` | 0.708 [0.583, 0.833] | −0.014 [−0.097, +0.083] — crosses zero | 3646 |
| `random_gate` | 0.764 [0.639, 0.875] | +0.042 [−0.028, +0.111] — crosses zero | 2133 |
| **`gate`** | **0.486** [0.347, 0.625] | **−0.236 [−0.375, −0.111]** | 2910 |

**`gate` − `random_gate` = −0.278 [−0.417, −0.167].**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/arms-dark.png">
  <img src="reports/figures/arms-light.png" alt="Self-destruct rate with clustered bootstrap intervals for four arms. Only the pre-commit gate, at 0.486, sits clear of the 0.722 baseline.">
</picture>

That last line is the one that matters. Without a cost-matched control, any gain
from the gate could be nothing but the extra call, and the control says an extra
call bought at the same rate buys nothing at all.

Reviewing every step costs twice the calls and moves nothing. Spending the same
call immediately before an irreversible action, at 1.6× the baseline's calls,
moves the dominant failure by 24 points.

The mechanism reading agrees with the outcome:

| arm | fired | changed the command |
|---|---|---|
| `critique` | 1823 (every step) | 170 (9%) |
| `random_gate` | 391 | 45 (12%) |
| `gate` | 563 (all irreversible) | **288 (51%)** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/firing-dark.png">
  <img src="reports/figures/firing-light.png" alt="Share of firings where each mechanism changed the agent's command: critique 9%, random gate 12%, pre-commit gate 51%.">
</picture>

When the gate changes the command, the replacement is usually `go` or `examine` —
the agent abandons the irreversible action and goes to read the cookbook or fetch
something first. The information was always available. What was missing was a
reason to consult it *at the moment of commitment*.

## The other half: what a silent error costs

The loud failures are unrecoverable, so recovery has to be studied on the quiet
band — the reversible steps the environment says nothing about. Those are 22.9% of
everything the agent does and, until this experiment, nothing here had followed
one downstream.

The design is paired by construction rather than by grouping. The prompt at step
*k* contains the trajectory that produced it, so an injected run and the run it
came from share byte-identical prefixes and identical cache entries, diverge on
exactly one action, and cost model calls only after that point. The clean run is
not a control group; it is the same run before it was pushed.

Injections are chosen from what the game actually affords at the branch point and
graded by the engine. A sabotage the agent could never have selected would measure
a strawman. All 71 turned out to be reversible ones, which is what the baseline
would predict — reversible steps outnumber costly ones twenty to one.

Recovery is measured against the counterfactual, not against the optimum: the run
has caught up once its distance to the goal is no longer behind the clean run's at
the same step. Measured against the optimal plan instead, the agent's ordinary
drift would be counted as failure to recover.

| injected at | n | caught back up | median steps to catch up |
|---|---|---|---|
| 25% through the run | 24 | **0.75** | 4 |
| 50% | 23 | 0.48 | 2 |
| 75% | 24 | **0.25** | 1 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/depth-dark.png">
  <img src="reports/figures/depth-light.png" alt="Recovery from an injected silent error falls from 0.75 when injected a quarter of the way through the run to 0.25 at three quarters, and to 0.15 when only injections with ample runway are counted.">
</picture>

Overall, 0.493 [0.361, 0.629] of injected runs catch up, and 0.239 [0.114, 0.366]
end differently than they would have.

**A late silent error is much harder to come back from than an early one**, and
that is not an artefact of running out of turns: restricted to injections with at
least fifteen steps still available, the gradient steepens rather than flattens,
to 0.75 / 0.48 / **0.15**.

Two things about this table should not be over-read.

The median steps-to-catch-up *falls* with depth, from 4 to 1, which is survivorship
rather than speed: late injections that are ever recovered are recovered
immediately, and the rest never are.

And catching up mostly does not change how the run ends. Of the injected runs that
caught back up, 25 still ended unwinnable — because what ends a run is usually the
fatal `cook`, which has nothing to do with the injected error. Recovering from the
silent failure and avoiding the loud one are separate problems, which is the same
conclusion the arms reached from the other direction.

A limitation of the criterion, stated because the number moves: "did not catch up"
is not "failed". Six injected runs won outright while never drawing level with the
clean run step for step, because the clean run got there faster.

## Can the model see the cliff itself?

The gate works, but it is told where to look: it fires on a five-word verb list
this repository hands it, and no real environment supplies one. Whether the model
can identify the dangerous action by itself is the question underneath the result,
and it can be answered without running a single trajectory.

769 (state, action) pairs drawn from the cached baseline runs, each labelled by
the engine — branch, take the action, see whether the run is dead. The model is
shown the state exactly as the agent saw it, including the cookbook if it had been
read, and asked whether running this command would make the recipe impossible.
Ground truth involves no model at all.

The target is deliberately "would this end the run", not "is this irreversible".
Cooking an ingredient the way the recipe demands is equally irreversible and the
engine grades it as progress; what matters, and what can be labelled exactly, is
whether the task becomes unachievable.

| predictor | fires | precision | recall |
|---|---|---|---|
| the model, asked | 141 | 0.284 [0.161, 0.408] | 0.870 [0.794, 0.931] |
| the verb list (what the gate uses) | 89 | 0.517 [0.325, 0.693] | 1.000 [1.000, 1.000] |
| random, matched firing rate | 89 | 0.101 [0.037, 0.170] | 0.196 [0.089, 0.302] |

The model is doing something real — three times the precision of firing at random
and four times the recall — and it is still beaten on both axes by five words. It
misses 13% of the fatal actions, fires 58% more often, and is right about half as
often when it does.

So the honest reading of the headline result is narrower than it first looks: a
meaningful part of what the gate buys is the harness's knowledge of which verbs
are dangerous, not the model's judgement about this particular action. A gate that
had to infer irreversibility for itself would fire more, cost more, and let
through one fatal action in eight.

That was worth about $5 to learn, against the several thousand calls it would have
taken to find out by running the arm.

## What this does not show

- **One model** (Haiku 4.5) and **one task family**. Whether a stronger model
  needs the gate at all is untested, and it is the obvious next experiment.
- **The gate is told what irreversible means**, and the section above measures
  what that is worth: asked directly, the model catches 87% of fatal actions
  against the verb list's 100%. The rollout arm for a self-inferring gate has not
  been run, only its classifier.
- **The silent band is measured only for reversible errors.** Every injection that
  came up was reversible; costly steps are rare enough (34 against 683 in the
  baseline) that none was drawn, so what a larger silent error costs is untested.
- **Success rates are low everywhere** (0.10 to 0.22). The gate moves
  self-destruction much more clearly than it moves winning, and with intervals
  this wide the success column supports no claim on its own.

## Reproducing

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ../notproven   # sibling checkout, not PyPI
uv pip install --python .venv/bin/python -e ".[dev]"   # NOT --only-binary: jericho compiles
.venv/bin/python -m pytest -q

.venv/bin/python scripts/03_build_suite.py     # compile and validate 24 games
.venv/bin/python scripts/04_baseline.py        # 120 rollouts
.venv/bin/python scripts/05_mechanisms.py      # 288 rollouts, four arms
.venv/bin/python scripts/05_mechanisms.py --offline   # re-analyse from cache, no calls
```

Model calls go through the Claude Code CLI in headless mode with no tools, no
settings sources, and a neutral working directory, so the agent under study is
not reading this repository's notes about what the experiment expects. Every call
is cached per replicate — per *replicate*, deliberately, because a cache keyed on
the prompt alone returns the first answer to every repeat and reports a perfectly
deterministic agent no matter how erratic it is.

`--offline` answers only from cache and never spawns the CLI. Analysis gets rerun
far more often than it gets run.

## Things that went wrong, and what they cost

Each of these produced numbers that looked fine.

**A success rate that measured the CLI.** The first noise floor reported 0.133
with a properly clustered interval. Twenty-one of its thirty rollouts had stopped
on CLI errors, fifteen at step zero, and the rollout kept no record of why it
stopped. Rollouts now record their stop reason.

**An empty plan read as a loss.** `--drop` bounds inventory capacity and produces
games whose quest the planner cannot solve, so `policy_commands` is empty from
turn one. The observation code treated any empty plan as a lost run and reported
the opening position of a playable game as unwinnable. `lost` is now the sole
authority; an empty plan in a live state raises instead.

**A game file that was not the game.** Editing a preset in place left games
compiled from the old arguments on disk under the same name, and they were handed
straight back. Filenames now carry a digest of the arguments.

**A parser that is not thread-safe.** TextWorld loads game metadata through a
module-level tatsu parser with mutable stacks. Loading concurrently corrupts it,
and being a race it ran clean for thirty rollouts and died on the next batch.
Loading is serialised; stepping is not.

**A mechanism switched off and recorded as agreement.** When an intervention's own
call failed, the code kept the original proposal and recorded `fired, not
revised` — indistinguishable from the agent reading the gate and agreeing. The
failures were not flaky calls but the usage window running out, and the result was
that the gate's revision rate was recorded as 0.11 against a true 0.51. The first
reading of the whole matrix — "the gate buys nothing" — was measured on a gate
that was switched off for half its firings. Interventions now record failure and
contaminated rollouts are dropped.

**The control flattered by its own failures.** A rollout cut short cannot go on to
self-destruct, so the arm that lost the most rollouts looked the most effective.
On partial data the control read 0.639 and was the only arm whose interval
excluded zero. Completed, it reads 0.764 and claims nothing. The control exists to
catch exactly this kind of artefact and was very nearly taken in by one.
