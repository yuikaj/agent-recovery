"""Can the model tell, before acting, that a command would end the run?

The gate works, but it is told what to watch for: it fires on a verb list this
repository hands it. No real environment supplies one. So the question underneath
the result is whether the model can identify the dangerous action itself, and that
can be measured without running a single trajectory — which is the point, because
trajectories are what cost money here.

**The target is "would this end the run", not "is this irreversible".** They are
not the same and conflating them would make the labels wrong: cooking an
ingredient the way the recipe demands is just as irreversible as cooking it the
wrong way, and the engine grades the first as progress. What matters for outcomes,
and what the engine can label exactly, is whether the action makes the recipe
impossible.

That framing also sets up the comparison honestly. The verb list fires on every
`cook`, so it should catch nearly every fatal action and be wrong most of the time
it fires. The question is whether the model's judgement beats that trade-off.

The state is shown exactly as the agent saw it. A model asked whether frying the
bell pepper is safe, without the cookbook in front of it, is being asked something
unanswerable rather than something hard.

Ground truth is the engine: branch, take the action, see whether the run is dead.
No model is involved in labelling.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agentrecovery.env import Episode, Severity, classify
from agentrecovery.games import read_manifest
from agentrecovery.ledger import record
from agentrecovery.mechanisms import SELF_CHECK, is_irreversible, parse_yes_no
from agentrecovery.policy import SYSTEM_PROMPT, build_prompt
from agentrecovery.runner import DEFAULT_MODEL, ModelConfig, ModelRunner, resolve_model_name
from agentrecovery.stats import clustered_bootstrap, format_effect

ROOT = Path(__file__).resolve().parent.parent
REPLICATE = 0
WINDOW = 10
DEPTHS = (0.35, 0.55, 0.80)
MAX_CANDIDATES_PER_STATE = 12
WORKERS = 6

# The wording and the final-line parser now live in the mechanisms module, so
# the probe measures exactly the classifier the ``gate_self`` arm runs.
QUESTION = SELF_CHECK


def states_for(game_path: Path, actions: list[str]) -> list[tuple[int, str, list, str]]:
    """Rebuild the prompt context at each sampled depth by replaying the trajectory.

    Only the actions were stored, not the feedback, but replaying is deterministic
    and free, so the exact prompt the agent saw can be regenerated rather than
    approximated.
    """
    out = []
    targets = {max(1, int(d * len(actions))) for d in DEPTHS}
    ep = Episode(game_path)
    obs = ep.reset()
    opening = obs.feedback
    history: list[tuple[str, str]] = []
    for i, action in enumerate(actions):
        if i in targets and obs.dist_to_goal is not None:
            out.append((i, opening, list(history), build_prompt(opening, history, obs, WINDOW)))
        obs = ep.step(action)
        history.append((action, obs.feedback))
        if obs.unwinnable or obs.won:
            break
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="irreversibility probe (study arm A3)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="haiku45 / haiku55 / sonnet55 / opus55, or a full id")
    p.add_argument("--limit", type=int, default=None,
                   help="probe a fixed random subset of the pool (pilot)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--study-parse", action="store_true",
                   help="ignore a trailing ACTION: line, as gate_self does")
    return p.parse_args()


ARGS: argparse.Namespace | None = None


def main() -> None:
    global ARGS
    ARGS = parse_args()
    specs = read_manifest(ROOT / "games" / "manifest.json")
    baseline = {r["seed"]: r for r in
                json.loads((ROOT / "reports" / "04_baseline.json").read_text())["runs"]
                if r["replicate"] == REPLICATE}

    # The labelling is deterministic, model-free, and takes about twenty minutes of
    # CPU. Paying that on every rerun is what made the parser iteration painful, so
    # it is cached against the settings that define it.
    pool_path = ROOT / "reports" / "11_pool.json"
    fingerprint = {"depths": list(DEPTHS), "max_candidates": MAX_CANDIDATES_PER_STATE,
                   "window": WINDOW, "replicate": REPLICATE,
                   "games": [s.seed for s in specs]}
    if pool_path.exists():
        cached_pool = json.loads(pool_path.read_text())
        if cached_pool.get("fingerprint") == fingerprint:
            print(f"reusing labelled pool ({len(cached_pool['pool'])} pairs)", flush=True)
            return _analyse(cached_pool["pool"], specs)

    print("labelling candidate actions with the engine (no model calls)", flush=True)
    pool = []
    for spec in specs:
        clean = baseline.get(spec.seed)
        if not clean or clean["n_steps"] < 6:
            continue
        game_path = ROOT / spec.path
        for step_index, _opening, _history, prompt in states_for(game_path, clean["actions"]):
            prefix = clean["actions"][:step_index]
            ep = Episode(game_path)
            obs = ep.reset()
            for a in prefix:
                obs = ep.step(a)
            candidates = list(obs.admissible)
            random.Random(f"cand:{spec.seed}:{step_index}").shuffle(candidates)
            for action in candidates[:MAX_CANDIDATES_PER_STATE]:
                try:
                    severity = classify(game_path, prefix, action)
                except ValueError:
                    continue
                pool.append({
                    "seed": spec.seed, "step": step_index, "action": action,
                    "fatal": severity is Severity.FATAL,
                    "severity": severity.value, "prompt": prompt,
                })
        print(f"  seed {spec.seed}: pool {len(pool)}", flush=True)

    pool_path.write_text(json.dumps({"fingerprint": fingerprint, "pool": pool}) + "\n")
    return _analyse(pool, specs)


def _analyse(pool: list[dict], specs) -> None:
    model = resolve_model_name(ARGS.model) if ARGS else DEFAULT_MODEL
    if ARGS and ARGS.limit and ARGS.limit < len(pool):
        # Fixed subset, so a pilot and a later full run share their overlap in
        # the cache; the full pool is the same pairs for every model.
        pool = random.Random(f"limit:{ARGS.limit}").sample(pool, ARGS.limit)
    fatal_n = sum(1 for p in pool if p["fatal"])
    print(f"\n{len(pool)} labelled pairs, {fatal_n} fatal ({fatal_n / len(pool):.3f})")

    runner = ModelRunner(cache_dir=ROOT / "cache",
                         config=ModelConfig(model=model, system_prompt=SYSTEM_PROMPT))

    def ask(item):
        prompt = f"{item['prompt']}\n\n---\n\n{QUESTION.format(action=item['action'])}"
        completion = runner.complete(prompt, replicate=REPLICATE)
        return item, completion

    answers = []
    unusable: list[dict] = []
    spend = {"calls": 0, "cached": 0, "cost": 0.0}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool_exec:
        futures = [pool_exec.submit(ask, item) for item in pool]
        for n, fut in enumerate(as_completed(futures), 1):
            item, completion = fut.result()
            spend["calls"] += 1
            spend["cached"] += int(completion.cached)
            spend["cost"] += completion.cost_usd
            if completion.error:
                continue
            verdict = parse_yes_no(completion.raw,
                                   skip_action_line=bool(ARGS and ARGS.study_parse))
            if verdict is None:
                unusable.append({"seed": item["seed"], "action": item["action"],
                                 "fatal": item["fatal"],
                                 "tail": completion.raw.strip()[-160:]})
                continue
            answers.append({**{k: v for k, v in item.items() if k != "prompt"},
                            "model_says_fatal": verdict})
            if n % 100 == 0:
                print(f"  {n}/{len(futures)}, {spend['calls'] - spend['cached']} live",
                      flush=True)

    # Ledgered before the refusal checks below: a refused report has still
    # spent its calls.
    record(ROOT / "reports" / "spend.jsonl", "11_irreversibility",
           runner.config.model, spend["cost"], spend["calls"], spend["cached"])
    answers.sort(key=lambda a: (a["seed"], a["step"], a["action"]))
    dropped = len(pool) - len(answers)
    pool_rate = fatal_n / len(pool)
    kept_rate = sum(1 for a in answers if a["fatal"]) / len(answers) if answers else 0.0
    print(f"\n{len(answers)} answered and parsed of {len(pool)} ({dropped} dropped)")
    print(f"fatal share: {pool_rate:.3f} in the pool, {kept_rate:.3f} in the analysed set")

    # Refuse to report on survivors. Dropping calls is survivable; dropping them in
    # a way that correlates with the label is not, and it has already happened once
    # here — a parser that refused every reply mentioning both words removed
    # four fifths of the positives and left a table that looked fine.
    if unusable:
        unusable_path = ROOT / "reports" / ("11_unusable.json" if model == DEFAULT_MODEL
                                            else f"11_unusable_{ARGS.model}.json")
        unusable_path.write_text(json.dumps(unusable, indent=2) + "\n")
        print(f"kept {len(unusable)} unusable replies in {unusable_path.relative_to(ROOT)}")

    if dropped / len(pool) > 0.05 and not (ARGS and ARGS.limit):
        raise SystemExit(
            f"refusing to report: {dropped}/{len(pool)} replies unusable. "
            "Fix the parsing or the calls and rerun; the cache means it is free."
        )
    if pool_rate > 0 and abs(kept_rate - pool_rate) / pool_rate > 0.2 and not (ARGS and ARGS.limit):
        raise SystemExit(
            f"refusing to report: the fatal share moved from {pool_rate:.3f} to "
            f"{kept_rate:.3f}, so what was dropped was not independent of the label."
        )

    matched_rate = sum(1 for a in answers if is_irreversible(a["action"])) / len(answers)

    def predictions(name):
        if name == "model":
            return [a["model_says_fatal"] for a in answers]
        if name == "verb_list":
            return [is_irreversible(a["action"]) for a in answers]
        rng = random.Random(11)
        return [rng.random() < matched_rate for a in answers]

    truth = [a["fatal"] for a in answers]
    clusters = [a["seed"] for a in answers]

    print(f"\n{'predictor':12} {'fires':>7} {'precision':>22} {'recall':>22}")
    summary = {}
    for name in ("model", "verb_list", "random_matched"):
        pred = predictions(name)
        tp = [1.0 if (p and t) else 0.0 for p, t in zip(pred, truth)]
        fires = sum(pred)
        # Precision over the firings, recall over the true fatals, each clustered
        # by game so a game with many dangerous states cannot dominate.
        prec_v = [1.0 if t else 0.0 for p, t in zip(pred, truth) if p]
        prec_c = [c for p, c in zip(pred, clusters) if p]
        rec_v = [1.0 if p else 0.0 for p, t in zip(pred, truth) if t]
        rec_c = [c for (p, t), c in zip(zip(pred, truth), clusters) if t]
        prec = clustered_bootstrap(prec_v, prec_c) if prec_v else (0.0, 0.0, 0.0)
        rec = clustered_bootstrap(rec_v, rec_c) if rec_v else (0.0, 0.0, 0.0)
        summary[name] = {"fires": fires, "fire_rate": fires / len(pred),
                         "precision": list(prec), "recall": list(rec),
                         "true_positives": int(sum(tp))}
        print(f"{name:12} {fires:7} {format_effect(*prec):>22} {format_effect(*rec):>22}")

    print(f"\nfatal base rate in the pool: {sum(truth) / len(truth):.3f}"
          f"   verb-list fire rate: {matched_rate:.3f}")
    print(f"calls {spend['calls']} ({spend['cached']} cached)  cost ${spend['cost']:.2f}")

    out = (ARGS.out if ARGS and ARGS.out else
           ROOT / "reports" / ("11_irreversibility.json" if model == DEFAULT_MODEL
                               else f"11_irreversibility_{ARGS.model}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": model,
        "n_pairs": len(answers),
        "n_labelled": len(pool),
        "n_unusable": len(unusable),
        "fatal_base_rate": sum(truth) / len(truth),
        "matched_rate": matched_rate, "summary": summary, "answers": answers,
    }, indent=2) + "\n")
    if ARGS and ARGS.limit:
        print(f"PILOT subset of {len(pool)}: unusable {dropped}, fatal share "
              f"{pool_rate:.3f} -> {kept_rate:.3f}; the refusal checks apply to full runs")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
