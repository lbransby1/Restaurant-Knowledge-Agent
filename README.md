# Culinary Knowledge Base

**Version 0.6.0.** See [Version 0.6.0](#version-060) for what changed and the measured numbers.

A restaurant and food knowledge base built in stages, following the IBM "Agentic AI and RAG" course. The project
turns free-text restaurant descriptions and food images into structured JSON, indexes them as vectors, and
searches them with metadata filters. Claude (`claude-opus-5-5`, through the Anthropic API) does the text and
vision work. The embedding and retrieval steps run locally.

| Stage | Course lab | What it does | Command |
|---|---|---|---|
| Structure text | Module 1, lab 1 | Turns 210 restaurant paragraphs into validated JSON | `extract` |
| Caption images | Module 1, lab 2 | Describes recipe images and review photos, adds captions to the JSON | `caption-recipes`, `caption-reviews` |
| Index | Module 2, lab 1 | Embeds restaurant text and recipe images into two Chroma collections | `index` |
| Manage | Module 3 exercise | Interactive menu to browse, add, edit and delete restaurants | `manage` |
| Retrieve | Module 2, lab 2 | Top-k similarity search with metadata filters | Python `Retriever`, and the notebook |
| Fuse | Module 2, lab 3 | Text and image results ranked together, with weighted scores | `search`, and the notebook |
| Agents | Module 3, lab 1 | Six specialized agents and six tasks that turn a user's history into recommendations | `recommend`, Python `run_recommendation_workflow`, and the notebook |
| Chat | Module 3, lab 3 | Gradio chat app: intent, preferences, recommendations, and adding restaurants | `chat`, and the notebook |

## Version 0.6.0

**Status:** experimental. A second chat architecture, one generator and one critic, sits beside the router and six agents, which
stay the default. It is not yet better on every suite: see the caveats. Full numbers in
[docs/evaluation/generator-critic-metrics.md](docs/evaluation/generator-critic-metrics.md).

### What changed in 0.6.0

- **Generator + critic** (`chat --architecture generator-critic`, `eval --architecture generator-critic`). One agent writes the reply and
  a second approves it or sends it back once with feedback. No router, intent classifier, preference extractor or specialist agents.
  Asking questions for vague requests is built in. Median bot time fell from 13.6 s to about 5.6 s.
- **Offer before printing a recipe** (`--offer-recipes`, off by default). Suggested dishes get one short sentence and a question; an
  explicit request for a recipe or its steps prints it straight away.
- **Two new eval suites**, `casual` (6) and `offer` (5), run with `eval --test casual` or `--test offer`.

### Caveats

- Test 1 is a little below the v0.5.2 baseline (22 / 25): the generator-critic runs scored 18 to 21, and the same code varied by three between runs.
  Regressions: `clarification_help`, `off_topic_capital`, `database_add_recipe` (prompt gaps; the old design used fixed text).
- With `--offer-recipes` the casual suite scored 4 / 6 on all three runs, against 5 to 6 without it.
- Each setting was run one to three times, with an LLM judge. Test 3 is not on this branch.

## Version 0.5.1

**Status:** Test 1 (single messages) passes 19 of 20 (95%). The one failure is a real bot gap: the gluten-free dessert reply
gives no recipe steps. Three Test 1 rubrics now also pass when the reply says the collection has no match, so this score is
not directly comparable with earlier runs. Full metrics, including the rubric changes, are in
[docs/evaluation/v0.5.1-metrics.md](docs/evaluation/v0.5.1-metrics.md).

### What changed in 0.5.1

- **Fit check.** The last agent compares the request with the reply. If something isn't met, it adds a short note above the
  reply and leaves the draft's text unchanged. It runs on every route.
- **Restaurant grounding.** The report names only restaurants from the retrieved list, and says so when nothing matches.
- **Recipe detail.** A request for a recipe gets its full ingredients and steps. A recipe is not described as smoky or
  gluten-free unless its ingredients or method show it.
- **Profile.** A chat request is not treated as a stated preference.
- **Debugging.** `eval --steps` prints every agent's output for each scenario. The JSON report keeps them too.

## Version 0.5.0

**Status:** the eval now has two tests. Test 1 (single messages) passes 15 of 20 (75%). Test 2 (conversations) passes 2 of 5 (40%).
Recipes now include full ingredients and steps, and the bot remembers the last four exchanges. Full metrics are in
[docs/evaluation/v0.5.0-metrics.md](docs/evaluation/v0.5.0-metrics.md).

### What changed in 0.5.0

- **Two tests.** Test 1 is single messages. Test 2 is conversations, meaning follow-ups that depend on the earlier exchange.
  Each test has its own score. Run one with `eval --test test1` or `eval --test test2`.
- **Recipe search.** Recipe requests search `data/processed/augmented_food_recipe.json` and put the full recipe, with its
  ingredients and numbered method, into the report. Restaurant-only requests skip the search.
- **Conversation memory.** The chat passes the last four exchanges to the intent classifier, the preference extractor and
  the report.
- **Token tracking.** Input and output tokens are recorded per stage, and replies that hit the output limit are counted.

### Still open

- Test 2: three of five conversation scenarios fail, including the restaurant-to-recipe follow-up and the closing thanks.
- Recipe count: "give me three recipes" can return fewer.
- The greeting reply doesn't greet the user.

## Version 0.4.0

**Status:** the router and parallel agents are in. The median bot time is 12.5 s, and the eval passes 13 of 19 scenarios.
Full metrics are in [docs/evaluation/v0.4.0-metrics.md](docs/evaluation/v0.4.0-metrics.md).

### What changed in 0.4.0

- **Router.** The intent picks the agents, with no extra model call. Recipe requests run the profile and the report only,
  and never query the index. Restaurant requests add retrieval and the food-style analysis. Both adds the trend analysis.
  Nutrition runs when the user has dietary restrictions. See `src/culinary_kb/agents/router.py`.
- **Parallel agents.** A task starts as soon as the tasks it reads have finished, so the independent analyses run together.
- **Scoped report.** The final recommendation only covers the route's scope.
- **Intent prompt.** "I feel like Thai food" is now a "both" example, which fixes the misroute.

### Headline numbers (sequential, 19 scenarios)

| | 0.3.0 | 0.4.0 |
|---|---|---|
| Passed | 8 / 19 | 13 / 19 |
| Bot time median | 30.4 s | 12.5 s |
| Bot time p90 | 47.6 s | 30.4 s |
| Input tokens median (request) | 8,063 | 2,166 |
| Output tokens median (request) | 5,268 | 2,264 |

### Still open

- Recipe answers have no ingredients or steps, and "three recipes" can come back as five.
- Restaurant fit: the judge fails the smoked-meat and sushi requests.
- The greeting reply doesn't greet the user.

## Version 0.3.0

**Status:** the behaviour bench is in place, and the chat is faster. The routing and parallel-agent fixes are not done yet,
so behaviour still fails 11 of 19 scenarios. Full metrics are in [docs/evaluation/v0.3.0-metrics.md](docs/evaluation/v0.3.0-metrics.md).

### What changed in 0.3.0

- **Behaviour evals.** `python -m culinary_kb eval` runs 19 scenarios through the chat bot. Each reply is checked for the route
  it took, for restaurant names where none belong, and by an LLM judge for scope, rubric and grounding.
- **Latency and token measurement.** Each request is timed per stage, and the input and output tokens are counted per stage.
  Every run writes the full breakdown to a JSON report.
- **Shorter agent outputs.** The six agent prompts now ask for compact output. Median output tokens per request fell from
  12,811 to 5,268. No reply is cut off at the 4,096-token limit any more. Before this change, 14 agent calls were cut off.
- **Truncation is detected.** A reply that hits the output limit is logged and counted in the eval report.
- **Token usage is returned by the Claude client,** through `AnthropicChatLLM.chat_usage`.

### Headline numbers

| | 0.2.0 | 0.3.0 |
|---|---|---|
| Median bot time, sequential | 75.5 s | 30.4 s |
| Median output tokens per request | not measured | 5,268 |
| Scenarios passed (of 19) | 6 | 8 |
| Replies cut off at the output limit | 14 agent calls | 0 |

Every run is recorded in [docs/evaluation/v0.3.0-metrics.md](docs/evaluation/v0.3.0-metrics.md), with the JSON reports in
[docs/evaluation/reports/](docs/evaluation/reports/).

### Still open

- Recipe-only requests still name restaurants. The workflow always retrieves restaurants and always writes both lists.
- "I feel like Thai food" is routed as restaurant-only.
- The six agents still run one after another, so trends, food style and nutrition could run in parallel.

## How the data flows

```
California-Culinary-Map.txt ──extract──► structured_restaurant_data.json ──┬──► index ──► data/processed/chroma
                                              ▲                            │   (restaurant_articles)
                                              └────── manage (add/edit) ───┘
Recipes.json + recipe images ──caption-recipes──► augmented_food_recipe.json ──► index ──► (food_images)
Synthetic-User-Reviews.json ──caption-reviews──► augmented_user_review.json
retriever (Python) ──► queries chroma ──► ranked, filtered results
```

Two identifiers join the data:

- `item_id` (1000001 and up) identifies a restaurant. Each review's `itemId` matches it.
- `recipe_id` (1 to 109) identifies a recipe. Its image is `recipe{id}.png`.

Recipes don't link to restaurants or reviews by any key. Review images are captioned from the review text, and
the caption is stored in that review's `image_captions`.

## Project layout

```
data/raw/                        Source files (inputs, never modified)
  California-Culinary-Map.txt    Lab 1 text
  lab2/                          Lab 2 JSON, image zip and extracted images (see setup)
data/processed/                  Generated outputs and the Chroma index (git-ignored)
notebooks/                       Course notebooks, kept for reference, and the filled-in M2L2 notebook
src/culinary_kb/
  __main__.py                    Command-line entry point (all subcommands)
  config.py                      Settings from the environment and .env
  llm.py                         Claude client: text and image requests
  schemas.py                     Pydantic Restaurant model (the data contract)
  storage.py                     Atomic JSON writes (temp file, then rename)
  ingestion/                     Turning raw data into structured JSON
    parsing.py                   Splits the lab 1 text into restaurant paragraphs
    prompts.py                   Lab 1 extraction and repair prompts
    extraction.py                Generate, validate, repair loop for one restaurant
    pipeline.py                  Lab 1 batch run over all paragraphs
    captioning.py                Lab 2 image captioning and JSON augmentation
  chat/                          Module 3, lab 3: the Gradio chatbot
    intent.py                    Classifies a message as restaurant, recipe, both, clarification or database
    preferences.py               Extracts cuisines, dietary needs, price and flavor from a message
    bot.py                       Routes each message to a reply, and runs the agent workflow for recommendations
    database.py                  Adds a restaurant with the same validation as manage (recipes not supported yet)
    app.py                       The Gradio interface: Chat, Add Restaurant, Add Recipe and About
    cli.py                       The chat command
  management/                    Maintaining the restaurant database
    console.py                   Menu: browse, view, add, edit, delete; plus the lab 3 functions
  indexing/                      The vector index
    vector_index.py              Builds the two Chroma collections and loads the local embedding models
  retrieval/                     Searching the index
    retriever.py                 Top-k search with metadata filters: restaurant text, image-to-image and text-to-image
    fusion.py                    Min-max normalisation and weighted fusion of the two result lists
  agents/                        Module 3, lab 1: six specialized agents for recommendations
    specs.py                     The agents (role, goal, backstory) and the six tasks, in run order
    prompts.py                   Builds each agent's system prompt and each task's user message
    workflow.py                  Runs the tasks in order and returns every output
    cli.py                       The recommend command: dry run, retrieval, and the real run
tests/                           Unit tests (no network, no model downloads; the models are faked)
```

## Setup

Requires Python 3.10 or newer. Use Python 3.12 if your system's default Python is a Microsoft Store alias.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

Edit `.env` and set `ANTHROPIC_API_KEY`. The Claude API is billed separately from a Claude.ai subscription.

The app reads `ANTHROPIC_API_KEY` from the environment first, and falls back to `.env` only when the variable isn't set.
A system or user environment variable with that name therefore overrides the key in `.env`. To check which key is in use,
run this in PowerShell, which prints only whether the variable is set and never its value:

```powershell
if ($env:ANTHROPIC_API_KEY) { 'set in the environment' } else { 'not set: the key comes from .env' }
``` Keep `.env` out of git,
which `.gitignore` already does.

The index needs the local embedding models. Install them with the `index` extra:

```powershell
pip install -e ".[index]"
```

The first `index` run downloads about 700 MB of models into your Hugging Face cache. CPU-only PyTorch is enough.

The chatbot needs Gradio. Install it with the `ui` extra:

```powershell
pip install -e ".[ui]"
pip install "fastapi==0.110.0" "starlette==0.36.3"
```

The second line matters. Newer FastAPI and Starlette releases break Gradio 4.x with a 500 error on the page.

For lab 2, download the three files from the lab notebook into `data/raw/lab2/`:

- `Recipes.json`
- `Synthetic-User-Reviews.json`
- `synthetic-recipe-images.zip`

Then extract the zip so the images end up in `data/raw/lab2/synthetic_recipe_images/`:

```powershell
Expand-Archive .\data\raw\lab2\synthetic-recipe-images.zip -DestinationPath .\data\raw\lab2
```

## Run

Run the steps in this order. Each one reads the output of the step before it.

```powershell
# 1. Lab 1: structure the restaurant text (uses Claude, one call per restaurant)
python -m culinary_kb extract --limit 5      # test on a few first
python -m culinary_kb extract

# 2. Lab 2: caption the images (uses Claude, one call per image)
python -m culinary_kb caption-recipes --limit 3
python -m culinary_kb caption-recipes
python -m culinary_kb caption-reviews

# 3. Build the vector index (local models, no API calls)
python -m culinary_kb index

# 4. Maintain the restaurant data (add needs the API key)
python -m culinary_kb manage

# 5. Open the chatbot in your browser at http://127.0.0.1:7860 (needs the ui extra and the API key)
python -m culinary_kb chat
python -m culinary_kb chat --retrieve   # the agents also get candidates from the index, filtered by cuisine and price
# With --retrieve, the chat searches with your message as the query. A cuisine preference becomes a text filter,
# and a price preference ($, $$, $$$, $$$$) becomes a "price at most" filter. Rebuild the index with `index` after
# upgrading, because price and rating are now stored with each restaurant.

# 5. Search restaurants and food images together (local models, no API calls)
python -m culinary_kb search "fresh sushi and minimalist presentation" --w-text 0.8 --w-img 0.2
```

Outputs in `data/processed/`:

- `structured_restaurant_data.json`: restaurant records with `item_id`.
- `augmented_food_recipe.json`: recipes with an `image_description` field.
- `augmented_user_review.json`: reviews with an `image_captions` list.
- `chroma/`: the vector index, with the collections `restaurant_articles` and `food_images`.
- `*.failures.json`: items that failed, written next to the output if any did.

### The manage menu

- **Browse** lists the restaurant names.
- **View** shows every field of one record.
- **Add** asks for the name, location, rating (0 to 5), price range (1 to 4 dollar signs), and then a description.
  Claude fills in the other fields from the description. If required fields are still empty, you're asked for a
  fuller description. Enter with nothing typed cancels.
- **Edit** shows each field with its current value. Press Enter to keep a value.
- **Delete** removes a record after you confirm.

Every write first copies the previous file to `structured_restaurant_data.json.bak`.

After you change the restaurant data, run `index` again so the search results match.

### Searching the index

The retriever is a Python class. The notebook `notebooks/M2L2-v1.ipynb` shows the same calls step by step.

```python
from culinary_kb.retrieval.retriever import Retriever

retriever = Retriever.from_defaults("data/processed/chroma")
for hit in retriever.search_restaurants("handmade pasta and romantic dinner", k=5, location="Pasadena"):
    print(hit.metadata["name"], hit.distance)
```

`search_images_by_text` runs a text query against the food images, using CLIP's text encoder.

`search_fused` (in `retrieval/fusion.py`) runs both searches and combines them into one ranked list:

```python
from culinary_kb.retrieval.fusion import search_fused

rows = search_fused(retriever, 'fresh sushi', w_text=0.8, w_img=0.2, top_n=5)
```

`search_restaurants` takes an optional `location` and `cuisine`. `cuisine` must match a stored food style exactly,
such as `Seafood` or `Mexican`. `search_images_like` finds recipe images that look like a given image file.

### Recommendation agents

The `agents` package implements the lab 3 design as a working pipeline. Six agents are defined, and the router runs only those a request needs. Each has its own
system prompt (role, goal and backstory) and task:

1. **User Profile Generator** reads the user's visit history and posts, and writes a profile.
2. **RAG Retriever** gets candidates from the index, then keeps the 20 restaurants and 20 recipes that fit the profile.
3. **Food Trend Analyst**, 4. **Food Style Expert** and 5. **Nutrition Expert** each analyse the candidates from their own view.
6. **Recommendation Expert** combines all of the above into five restaurant and five recipe recommendations.

From the command line, `recommend` takes a text file with the user's history (a sample is in
`data/raw/sample_user_history.txt`):

```powershell
# Check the wiring and the prompts. No API key, no API calls.
python -m culinary_kb recommend data/raw/sample_user_history.txt --dry-run
python -m culinary_kb recommend data/raw/sample_user_history.txt --dry-run --show-prompts

# Also fetch candidates from the local index (needs the index extra and a built index). Still no API calls.
python -m culinary_kb recommend data/raw/sample_user_history.txt --dry-run --retrieve

# The real run: six Claude calls. Needs ANTHROPIC_API_KEY.
python -m culinary_kb recommend data/raw/sample_user_history.txt --retrieve
python -m culinary_kb recommend data/raw/sample_user_history.txt --steps --out data/processed/recommendations.json
```

Options: `--k` (candidates from the index, default 20), `--location` (filter the index by location), `--steps`
(print every task's output, not only the final report), `--out` (save all outputs as JSON), `--light-model` (default
`claude-haiku-5-5`), `--heavy-model` (default `LLM_MODEL`). `--dry-run` also shows which model each task would use.

Pass in the user's data and, optionally, a function that queries the index:

```python
from culinary_kb.agents import run_recommendation_workflow
from culinary_kb.config import Settings
from culinary_kb.llm import build_llm
from culinary_kb.retrieval.retriever import Retriever

llm = build_llm(Settings.from_env())
retriever = Retriever.from_defaults("data/processed/chroma")

def retrieve(profile: str) -> str:
    hits = retriever.search_restaurants(profile, k=20)
    return "\n".join(f"{hit.metadata['name']} (distance {hit.distance:.3f})" for hit in hits)

result = run_recommendation_workflow(llm, user_data=open("user_history.txt", encoding="utf-8").read(), retrieve=retrieve)
print(result.outputs["generate_profile"])
print(result.recommendations)
```

`result.outputs` holds every task's reply, keyed by task name (`generate_profile`, `retrieve_candidates`,
`analyze_trends`, `analyze_food_styles`, `evaluate_nutrition`, `generate_recommendations`). Without `retrieve`, the
retriever task works from the profile alone, and the other tasks say that no index was queried.

The workflow makes one Claude call per task it runs. Since 0.4.0, a router decides which tasks run for each request, and independent tasks run in parallel. Each call reads the profile, the
candidates and the earlier results that task needs.

**Models.** All six tasks run on the light model, `claude-haiku-5-5`, to keep costs down. Change it with
`--light-model`. Each task has a `tier` in `agents/specs.py`. A task marked `heavy` runs on the `--heavy-model` client
(default `LLM_MODEL`). No task is marked heavy now, so `--heavy-model` has no effect.

## Behaviour evals

`eval` runs scenarios against the chat bot. Each reply gets three checks: the route it chose (deterministic), no restaurant
names in a recipe, help or database reply (deterministic), and an LLM judge (Claude Opus) that checks the scope, the rubric and
whether every named restaurant is in the database. Scenarios live in `src/culinary_kb/evals/scenarios.py`. Each run writes the
full replies to `data/processed/evals/eval-<timestamp>.json`. Scenarios use the same light model as `chat`. The command
exits with 1 if any scenario fails.

```powershell
python -m culinary_kb eval --list                 # the scenario ids
python -m culinary_kb eval --only feel_like_thai  # one or more ids, comma-separated
python -m culinary_kb eval                        # retrieval is on by default, as in chat --retrieve
python -m culinary_kb eval --no-retrieve          # run without the index
```

Each request is timed. The output has a table of bot time per scenario, and a latency table with the median, 90th percentile
and max for the whole request, retrieval, the intent and preference calls, and each agent task. The judge's time is listed
separately and isn't part of bot time. Index loading happens once before the run, so it isn't counted. Latency numbers need
`--workers 1` (the default). Running scenarios at the same time slows each one down. The report also keeps every timing.

## Test

```powershell
pytest
```

The tests cover the eval harness and its timing (with fake models), parsing, schemas, the extraction and repair loop, lab 2 captioning, the manage menu, the index
(including rebuilding it), the retriever, and the agent workflow (task order, inputs and retrieval). They use fake models and small temporary indexes, so they run
without network access or API calls. The real models are only exercised by `index` and by the notebook.

## Notebooks

- `notebooks/M3L3-Build-Chatbot-Interface-v1.ipynb`: the lesson 3 notebook, filled in. It builds the chat handler, the
  intent and preference functions, and the Gradio tabs. It calls Claude through a small wrapper, so the lab's functions run
  unchanged. Its last cell doesn't launch the app, because the lab's `share=True` would publish a public link.
- `notebooks/M1L2_Process_Multimodal_Data_with_LLMs.ipynb`, `notebooks/Structure Text and Multimodal Data with LLMs.ipynb`,
  `notebooks/M2L1-v1.ipynb`: the course notebooks, kept for reference. They use watsonx or a different setup.
- `notebooks/M2L3-v1.ipynb`: the lesson 3 notebook, filled in. It adds text-to-image search with CLIP, normalises the
  two score sets, and compares a text-heavy and an image-heavy fusion of the same query.
- `notebooks/M2L2-v1.ipynb`: the lesson 2 notebook, filled in. It reads the index from `data/processed/chroma`
  and runs three demos: an unfiltered restaurant search, a restaurant search filtered by location, and an
  image-to-image search with a cuisine filter. The notebook uses LangChain's Chroma wrapper, so its install cell
  installs the lab's pinned LangChain packages.
- `notebooks/M3L1-Design-Specialized-Agents-v1.ipynb`: the lesson 1 notebook (module 3), filled in. It defines the six
  agents and their tasks, answers the checkpoint questions, and tests the User Profile Generator with a sample user.
  The lab's OpenAI calls are replaced with Claude, so it reads `ANTHROPIC_API_KEY` from `.env`. The `src/culinary_kb/agents`
  package is the same design in code.

## Design notes

- **One interface for the model.** `ChatLLM` has `chat` (text) and `chat_with_image`. The ingestion and captioning
  code depend only on that interface, so tests use a fake model.
- **Validate before trusting.** Lab 1 output is parsed against the `Restaurant` schema. Invalid output goes back to
  the model with the error message, up to `LLM_MAX_REPAIR_ATTEMPTS` times.
- **Fault isolation.** One bad item doesn't stop a batch. Failures are recorded in a `*.failures.json` file.
- **Atomic writes.** Outputs go to a temp file and are then renamed, so an interrupted run never leaves a half-written
  JSON file.
- **Rebuild the index from scratch.** `index` deletes and recreates both collections on every run, so no stale vectors
  remain. It doesn't delete the database folder, because Windows keeps the files locked while Chroma has them open.
- **Match images by id, not by position.** Recipe images are paired with their recipes by the number in the file name.
  Pairing sorted files with recipes by position would mix up most of them, since sorting puts `recipe10.png` before
  `recipe2.png`.
- **The embedding models are local.** Claude has no embedding API. Both embedding models run on the CPU, so building the
  index makes no API calls. Queries are embedded with the same models that built the index, so they're comparable.
- **Settings from the environment.** No credentials in code. `LLM_MODEL` and `ANTHROPIC_EFFORT` change the model and
  effort level.

## Known limits

- The restaurant database has 212 records, not the 210 from lab 1. The two extra records, GDK (London, item 1000213)
  and Mc Donalds (Southgate, item 1000214), were added through `manage`. Lab 1's 210 records end at item 1000210.
- `search_restaurants` matches `cuisine` exactly. Free-text cuisine queries need an embedding search rather than a filter.
- The index build can't run while another process has the database open.
- The chatbot ignores earlier messages in the conversation. Each message is handled on its own.
- Adding a restaurant from the chat saves it to the file, but search won't show it until you run `index`.
- The Add Recipe tab doesn't save anything yet. Recipes come from the lab 2 data.
- A recommendation takes about 13 seconds (median, measured sequentially in 0.4.0). The router runs only the agents a request needs, and independent agents run in parallel.
- The chat app only listens on 127.0.0.1, so it's reachable from this computer only.
- Image search by text isn't implemented. Only image-to-image search is.
- The `manage` menu and the `Retriever` use the same local embedding models, which need about 700 MB of disk and
  several seconds to load.
- Fusion uses min-max normalisation within each result list. The best candidate in each list always scores 1.0,
  even if it's a weak match, so a weak image can outrank a strong restaurant. Tune `w_text` and `w_img` by checking
  real queries, not by trusting the scores as absolute values.
- The lab 3 screenshot (`M3L1_food_style_expert_goal.jpg` or `.png`) has to be taken by hand from the notebook. It isn't generated.
- Some restaurants appear twice with identical details (for example, "The Neon Koi", items 1000156 and 1000186).
  These come from the source text and aren't removed by the pipeline. "Saffron Cable" and "The Saffron Cable" are
  another such pair, so a budget Indian search can show the same restaurant twice.
- The data has only four distinct Indian restaurants (five records, counting the Saffron Cable duplicate). A search for
  Indian food can return only those, however good the filters are.
- The chat's retrieval searches restaurants only. Recipes aren't retrieved for chat requests.
