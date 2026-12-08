# Experiment: generator + critic vs router + specialised agents

**Branch:** `exp/generator-critic` (from v0.5.2, `96a940a`). Flag: `--architecture generator-critic` on `eval` and `chat`. Default is unchanged.
**Same eval, same judge** (`claude-opus-5-5`), bot model `claude-haiku-5-5`, retrieval on, 1 worker.
**Baseline (v0.5.2, `--ask-when-vague`):** [reports/eval-20261208-120459.json](reports/eval-20261208-120459.json), log `reports/baseline-v0.5.2-generator-critic-branch.log`.
**Experiment:** [reports/eval-20261208-121056.json](reports/eval-20261208-121056.json), log `reports/generator-critic-run.log`.

The six casual scenarios were written before the bot change and are scored as their own suite, so Test 1 and Test 2 stay comparable.
Test 3 (topic changes) lives on `eval/topic-switch` and is not in this branch, so it was not run.

## Scores

| Suite | v0.5.2 | Generator + critic |
|---|---|---|
| Test 1: single messages (25) | **22 / 25** (88%) | 21 / 25 (84%) |
| Test 2: conversations (5) | 2 / 5 (40%) | **5 / 5** (100%) |
| Casual conversation (6, new) | 2 / 6 (33%) | **6 / 6** (100%) |
| All (36) | 26 / 36 | **32 / 36** |

## Latency and tokens (bot only)

| | v0.5.2 | Generator + critic |
|---|---|---|
| Median | 13.6 s | **5.6 s** |
| p90 | 27.8 s | **9.1 s** |
| Max | 35.7 s | **15.0 s** |
| Tokens per request, input / output (median) | 5239 / 2604 | 5558 / 1124 |

The critic sent 11 of 36 drafts back for one rewrite (3 model calls instead of 2).

## Test 1, scenario by scenario

- **Fixed:** `vague_help_me_decide`, `vague_surprise_me`.
- **Regressed (3):** `clarification_help` (never mentions the database tabs), `off_topic_capital` (answers "Paris" and recommends recipes), `database_add_recipe` (labelled `clarification`, sends the user to a notes app).
- **Failed on both:** `recipe_gluten_free_dessert`.

All three regressions are prompt gaps in the generator, not a limit of the design: the old code answered these with fixed text. Test 1 is below its baseline, so by the merge rules this does not merge as it stands.

## Not yet tested / caveats

- No preference extraction, so the restaurant search has no cuisine or price filter. Budget scenarios passed, but the sample is small.
- One run per architecture, 36 scenarios, an LLM judge. A one-scenario difference in Test 1 is within noise.
- The critic's rewrite rate (31%) and the extra cost of those rewrites are in the latency above.

---

# Follow-up: offer the recipe before printing it (`--offer-recipes`)

**Change.** With `--architecture generator-critic --offer-recipes`, when the bot *suggests* dishes (ideas, what to cook, a mood or
cuisine) it gives one short sentence per dish and asks whether the user wants the full recipe and steps. When the user asks outright
for a recipe, how to make a dish, or the steps, or accepts an offer or picks a dish, it prints the recipe straight away. Off by
default; with the flag off the prompts are unchanged.

**Eval first.** A new `offer` suite (5 scenarios: suggest, mood, accept, decline, pick one of two) was written before the code.
Two existing rubrics were relabelled on purpose, because they required ingredients and steps from a suggestion request:
`casual_answers_the_questions` and `casual_changed_mind_stay_in`. `offer_pick_one_of_two` was fixed after run 1: it named a dish
that isn't in the recipe collection (Vegetable Fried Rice), so the bot was right to refuse it.

| Run (generator-critic, 41 scenarios) | Test 1 (25) | Test 2 (5) | Casual (6) | Offer (5) | Median s |
|---|---|---|---|---|---|
| Flag off, run A | 18 | 5 | 5 | 3 | 6.2 |
| Flag on, run 1 | 21 | 5 | 4 | 3 | 5.9 |
| Flag on, run 2 (pitch: under 20 words, no times) | 20 | 5 | 4 | 5 | 5.6 |
| Flag on, run 3 (pitch: under 25 words, time allowed) | 19 | 5 | 4 | 5 | 5.4 |

The flag-off offer suite was re-run alone after the scenario fix: 3 / 5. Reports are in `reports/` (`offer-*.log`, `eval-20261208-12*.json`, `eval-20261208-13*.json`).

**Reading it.**
- The behaviour works: the offer suite goes 3 / 5 to 5 / 5 in the last two runs, and latency doesn't change.
- Test 1 moves between 18 and 21 across runs with the same code, so the flag's effect there is inside the noise.
- **The casual suite is below baseline** (4 / 6 on every flagged run, against 5 or 6 with the flag off). The failing scenarios differ from run to run
  (`casual_too_heavy_refine` fails in all three, and also failed once with the flag off), so some of this is noise, but it is a consistent drop.
  By the merge rules this does not merge until that is explained or fixed.
- The prompt was tuned twice on this same eval set, so the offer suite's 5 / 5 is optimistic. Run 2's "no times" wording removed cook times and
  broke a 30-minute request; run 3 restored them.
