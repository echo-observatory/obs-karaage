# obs-karaage

Karaage infers attributable statements from English news articles. Each statement comes with the actor who made it, a rephrased version that stands alone, and the excerpt of the text it comes from.
It is the "Infer statements" step of the Observatory pipeline; see the `pipeline` repo for how the components fit together.

**Status:** the latest release is 3.1.0. Releases start at 1.1.0, the first of Karaage as a versioned package. Each release is on GitHub, with its package, a requirements file of the exact dependency versions it was tested with, and a reference run on the test articles whose responses the tests record.

## Quick start

On the test dataset of 30 articles, with [uv](https://docs.astral.sh/uv/) and [LM Studio](https://lmstudio.ai/):

1. In LM Studio, on Apple silicon, download the model `qwen/qwen3.6-35b-a3b` in its MLX 4-bit build (about 20 GB), load it with a context length of at least 8,000 tokens, and start the local server.
2. From a clone of this repo:

   ```bash
   uv sync
   uv run karaage download-models
   uv run karaage run --input data/test-datasets/wikinews-piracy-30/articles.jsonl --output out/ --report --field published_at=date
   ```

3. Open `out/index.html` for an overview of the run, `out/19.html` to see how one article was processed, and `out/19.json` for its output.

The run takes about 12 minutes on an Apple M5 Pro laptop. You can interrupt it at any time: the same command resumes where it stopped.

## How it works

Karaage runs six steps on each text, and a seventh when a topic anchor is given, one module each in `src/karaage/`:

1. **Segmentation:** splits the text into clause-level segments, with spaCy and benepar, and cuts where a speaker's words start and end: at quote marks, around cues such as "she said", and before reported clauses.
2. **Attribution:** an LLM assigns the segments to the actors quoted or cited in the text. Segments in the text's own voice go to `base_author`.
3. **Excerpts:** groups consecutive segments into excerpts of about 2,000 characters at most, each dominated by one actor where possible.
4. **Extraction:** an LLM states the main point of the text, then extracts up to four statements per actor and excerpt. The text's own voice gets statements only when they are asked for (see [Narrator's statements](#narrators-statements)).
5. **Rephrasing:** an LLM rewrites each statement so that it stands alone, with the text's main point as backdrop, and the corpus's topic anchor when one is given (see [Topic anchor](#topic-anchor)).
6. **Validation:** an LLM checks that each statement, as rephrased, is in the text and attributed to the right actor. It sees the excerpts that rephrasing saw. Statements that fail are kept in the output, marked as rejected.
7. **Articulation:** with a topic anchor, an LLM says how each valid statement connects to it, next to the statement, never in it, and a second call checks the connection. A statement for which no connection is found is flagged, not dropped (see [Articulation](#articulation)).

Karaage never modifies the text: all offsets point into the text as given. It doesn't paraphrase statements since 3.0.0: see [Statements and the source's wording](#statements-and-the-sources-wording).

## Installation

Karaage needs Python 3.12 or later.

**A release,** from its git tag:

```bash
pip install "obs-karaage @ git+https://github.com/echo-observatory/obs-karaage@v1.4.0"
karaage download-models
```

pip resolves the dependencies' versions within the bounds of `pyproject.toml`, and library versions can change the output. For the exact versions a release was tested with, download its requirements file and wheel from the [release page](https://github.com/echo-observatory/obs-karaage/releases):

```bash
pip install -r obs-karaage-1.4.0-requirements.txt
pip install --no-deps obs_karaage-1.4.0-py3-none-any.whl
karaage download-models
```

The package is named `obs-karaage` because `karaage` on PyPI is an unrelated project; the import name and the command are `karaage`. Karaage is not published on PyPI.

**From a clone,** with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/echo-observatory/obs-karaage.git
cd obs-karaage
git checkout v1.4.0              # or stay on main for the development version
uv sync                          # creates .venv with the exact versions in uv.lock
uv run karaage download-models
```

`uv sync` installs the library versions pinned in `uv.lock`. Library versions can change the output, so use it for any run whose results matter; `pip` resolves versions within the bounds of `pyproject.toml` instead.
In a clone, prefix commands with `uv run`, or activate `.venv`.

`karaage download-models` puts the benepar parser in `~/nltk_data`. The spaCy model is installed as a dependency. Karaage needs no embedding model since 3.0.0; `--profile` is still accepted, and ignored.

## Configuration

Karaage needs a **profile**, which says which model to use, on which backend and in which build, and how to drive it. The backend is where the model runs; how to reach it, its URL and API key, is local.
Set them with `KARAAGE_*` environment variables, or in a `.env` file in the working directory or one of its parents. Copy [`.env.example`](.env.example) to start.

| Variable | Meaning | Default |
| --- | --- | --- |
| `KARAAGE_PROFILE` | a shipped profile name, or the path to a profile file | `qwen3.6-35b-a3b` |
| `KARAAGE_BASE_URL` | API base URL of the profile's backend | `http://127.0.0.1:1234/v1` for LM Studio, `https://openrouter.ai/api/v1` for OpenRouter |
| `KARAAGE_API_KEY` | API key, required for profiles on OpenRouter or another OpenAI-compatible server | none needed for LM Studio |

Before 1.2.0, `KARAAGE_BACKEND` chose the backend. The profile does now, and Karaage refuses to run while `KARAAGE_BACKEND` is set, so that a run doesn't go elsewhere than intended.

> **Team rule:** Retriever data must never be sent to OpenRouter or any other external API, and what is published from it is always distanced from the source's wording. Karaage does not check this; process such data with a profile on a local backend, such as the default profile on LM Studio. Since 3.0.0, the distancing is done in claim inference (`obs-claim-builder`, with paraphrasing on), not here: Karaage's statements can be close to the source.

### Backends

- **LM Studio:** download the profile's build of its model, and load it with a context length of at least the profile's `context_tokens` (8,000 for the default profile). Karaage turns the model's reasoning off in each request, so no other setting is needed. It refuses to run when LM Studio has another build of the model than the profile's, warns when the model is not loaded or its context is too short, and records the build (format and quantisation) in each output.
- **OpenRouter:** set `KARAAGE_API_KEY`. Requests ask for providers that support every parameter sent, don't keep the data, and run the model at the precision the profile allows. Each output records the providers that served it.
- **Other OpenAI-compatible servers** (`openai` in a profile): set `KARAAGE_BASE_URL` and `KARAAGE_API_KEY`. Karaage can't read or check the build these serve.

### Profiles

A profile fixes the model, the backend and build it runs on, and how it is driven, since all of them change the answers. A release ships named profiles, and outputs record the profile they were made with.

| Profile | Runs | For |
| --- | --- | --- |
| `qwen3.6-35b-a3b` (default) | Qwen3.6 35B-A3B on LM Studio, MLX 4-bit, with reasoning off: a mixture-of-experts model, fast, and more accurate than Qwen3.5 9B in the attribution eval | any data |
| `qwen4-35b-a3b` | Qwen4 35B-A3B on LM Studio, MLX 4-bit, with reasoning off: the successor of the default's model, less accurate in the attribution eval with prompts tuned for Qwen3.6, and about twice as slow | any data |
| `qwen3.8-27b` | Qwen3.8 27B on LM Studio, MLX 4-bit, with reasoning off: the most precise attribution in the attribution eval, about nine times slower than the default | any data |
| `qwen3.5-9b` | Qwen3.5 9B on LM Studio, MLX 4-bit, with reasoning off: the default up to 1.5.0 | any data |
| `qwen3.5-9b-openrouter` | Qwen3.5 9B with the same settings on OpenRouter, from bf16 providers only | public data only (team rule above) |

A custom profile is a TOML file shaped like [`src/karaage/profiles/qwen3.6-35b-a3b.toml`](src/karaage/profiles/qwen3.6-35b-a3b.toml), with a name of its own. Pass its path as the profile; outputs label it `custom:<name>`.

```toml
name = "my-profile"
description = "What this profile is for."
context_tokens = 8000            # LM Studio must load the model with at least this context length
temperature = 0
# seed = 0                       # optional; sent with every request when set

[backends.lmstudio]              # exactly one section: the backend the profile runs on
model = "qwen/qwen3.6-35b-a3b"   # the model id on that backend
reasoning_off = "request-parameter"
format = "mlx"                   # the build, as LM Studio reports it
quantization = "4bit"
```

The backend section names the build where the backend allows it:
- `lmstudio`: `format` and `quantization`, both required, as LM Studio reports them (for example `gguf` and `Q4_K_M` for a GGUF build);
- `openrouter`: `quantizations`, the precisions allowed (for example `["bf16"]`), or `providers`, the only providers allowed, by their OpenRouter slugs (for example `["deepinfra"]`), or both;
- `openai`, for any other OpenAI-compatible server: no build keys, since Karaage can't check them.

`reasoning_off` says how to turn the model's reasoning off:
- `none`: the model does not reason;
- `no-think-tag`: `/no_think` before the system prompt;
- `prefill-empty-think`: an empty `<think></think>` block at the start of the answer;
- `request-parameter`: the backend's reasoning parameter.

Unknown keys are errors, so that a typo can't fall back to a default silently.

## Running

### Input

Documents, in English. Karaage does not translate: sources in other languages must be translated beforehand.

| Field | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Document id, unique in the run. Integers are accepted and written as strings. |
| `text` | yes | The text. |
| `title` | no | Title or headline, given to the model as context when it states the text's main point. |
| `published_at` | no | Publication date or time, used the same way. |
| `narrator_statements` | no | `true` or `false`: whether to extract this document's narrator statements, overriding the run's setting (see [Narrator's statements](#narrators-statements)). |

### Command line

`karaage run` reads a JSONL file, one document per line:

```bash
karaage run --input docs.jsonl --output out/ [--report] [--profile NAME] [--narrator-statements] [--topic-anchor FILE] [--no-articulation] [--verbose] [--field FIELD=NAME]...
```

- **Output:** `out/<id>.json` for each document, and with `--report` `out/<id>.html` and the run's overview, `out/index.html`. Characters unsafe in file names are percent-encoded, e.g. id `a/b` gives `a%2Fb.json`. With `--report`, a document whose file name would be `index` is refused.
- **Field names:** `--field FIELD=NAME` reads a field under another name, e.g. `--field published_at=date`.
- **Input check:** every line is checked before anything runs: valid JSON, an id and a text, and unique ids. Ids that differ only by case are refused, since some file systems ignore case.
- **Narrator's statements:** `--narrator-statements` asks for them; see [Narrator's statements](#narrators-statements).
- **Topic anchor:** `--topic-anchor FILE` gives the corpus's anchor; see [Topic anchor](#topic-anchor). `--no-articulation` keeps it from articulating the statements; see [Articulation](#articulation).
- **Debug logs:** `--verbose` writes them on stderr; see [Debug logs](#debug-logs).
- **Resume:** running the same command again skips the documents whose output is `ok` and was made from the same text. Documents that failed or are partial are run again, so the same command also retries them.
- **Summary:** at the end, the number of documents per status, and the time per 1,000 characters.
- **Exit code:** 0 when no document failed, 1 when one did, 2 when the input can't be run.

`karaage run --help` lists the options.

### Python

```python
import karaage

resources = karaage.setup()   # or e.g. karaage.setup(profile="my-profile.toml")
result = karaage.run({"id": "doc-1", "text": text, "title": title}, resources)   # narrator_statements=True, topic_anchor="…", articulation=False
result.data                   # the output, described below
karaage.save(result, data_path="out/doc-1.json", html_path="out/doc-1.html")
```

`setup()` loads the models and connects to the profile's backend once per session; its keyword arguments (`profile`, `base_url`, `api_key`) override the environment.
`run()` processes one document and does not raise when a step fails: the output then has the status `failed`, with the error.
`karaage.batch.read_documents()` and `karaage.batch.run_documents()` do what `karaage run` does.

[`examples/using-karaage-from-python.ipynb`](examples/using-karaage-from-python.ipynb) walks through these on the test dataset. To open it: `uv run --with jupyter jupyter lab examples/using-karaage-from-python.ipynb`.

### Debug logs

Karaage logs what happens inside a run with Python's `logging` module, one logger per module (`karaage.<module>`), at debug level. The logs are silent unless turned on:

- **LLM calls** (`karaage.llm`): each call's name, user prompt, raw answer, finish reason, token usage and duration. In the test suite's replay mode, this shows a recorded article's prompts and answers without an LLM backend.
- **Segmentation:** how the layers cut the text and why, the cuts each layer made, the forced boundaries, the number of coarse segments, and the sentences benepar failed on, which stay unsplit.
- **Attribution:** the estimated size of each part of the text, where it is split to fit the context, and the actors' ranges before and after range resolution.
- **Excerpts:** the weighted HHI before and after hill-climbing, and the number of moves.
- **Extraction:** for each excerpt, the actors queried, and those left out: the sources only described, and the narrator unless asked for.

`karaage run --verbose` turns on every Karaage logger, on stderr. In Python:

```python
import logging
logging.basicConfig(format="%(name)s: %(message)s")
logging.getLogger("karaage").setLevel(logging.DEBUG)   # or "karaage.attribution" for one step
```

Debug logs contain the text. Keep logs of runs on other corpora out of the repo (`AGENTS.md`, Data).

### Statements and the source's wording

Up to 2.4.0, Karaage paraphrased the statements too close to their excerpt's wording, and rejected those that stayed too close ("too similar to source"). Since 3.0.0 it doesn't (#106). Rephrasing makes a statement stand alone, and validation checks it against the source with no paraphrase in between. Distancing the wording is done once, where what is published is written: in claim inference, which measures each claim against the excerpts of its statements, with the same measure, and paraphrases it when it is too close (`obs-claim-builder`).

So a statement can be close to its source's wording, and so can the HTML report. Karaage's outputs are handled as holding source text, and claim inference must run with paraphrasing on for data whose wording may not be reproduced, such as Retriever data.

### Narrator's statements

By default, Karaage extracts statements only for the actors that a text quotes or cites, not for its own voice (`base_author`). Their statements are often not used: the naive claim builder sets them aside by default. Skipping them saves the extraction, rephrasing, paraphrasing and validation calls they would cost. The narrator's text is still identified: it is the text in no actor's span.

`--narrator-statements`, or `narrator_statements=True` in Python, asks for them. A document's own `narrator_statements` field, `true` or `false`, overrides the run's setting, so that a caller can ask for them for some documents only, such as opinion pieces. The output records the setting used in `provenance.narrator_statements`.

The sources the text does not name but only describes, such as "officials" or "a man", never get statements, since a statement is only of use with someone to attribute it to. Attribution gives them the kind `unknown` (`null` in the output, with `named` false) and the description as their name, and they stay among the actors, with their spans. From 1.6.0 to 3.0.2, asking for the narrator's statements also asked for theirs.

### Topic anchor

A topic anchor is a short English description of the centre of a corpus's discussion, written by `obs-topic-anchor` from the corpus's query, then rewritten by a person. `--topic-anchor FILE` reads it from that tool's output, a JSONL file of one line, taking its `topic_anchor` field. In Python, `topic_anchor="…"` gives the text itself.

Rephrasing then uses the anchor as a nudge: among the context the excerpts give, it prefers what connects a statement to that centre (#88). The anchor never changes what a statement claims. Nothing is taken from it into a statement, and a statement far from the centre takes little or no context from it, rather than being tied to the topic. It is a centre, not a border, so no statement is dropped for being off topic.

With an anchor, each valid statement is also articulated with it (see [Articulation](#articulation)).

Without an anchor, the main point alone places the statements, as before, and nothing is articulated. The output records the anchor in `provenance.topic_anchor` (`null` without one), and the HTML report shows it under Rephrasing and Articulation. Karaage reads only the anchor, not its `scope` (obs-topic-anchor 0.3.0 and later).

### Articulation

A statement can be valid and stand alone, and still leave a reader asking what it has to do with the corpus: it bears on the topic through something it doesn't say, which the article often says near it. Rephrasing can't add it, since it keeps to the actor's words, and the link is often the journalist's fact. Claim inference reads the source only to measure how close its claims are to it. So when a topic anchor is given, step 7 articulates each valid statement with it, and writes the result next to the statement, never into it (#105).

**The rule.** When the statement makes its link to the anchor plain, we follow the actor's argument: it is `explicit`. When it doesn't, a connection is assumed to exist, since the article was selected for the topic, and is made explicit: from the text when the text states it (`text`), otherwise from general knowledge (`general_knowledge`). Only when no concrete connection can be found is the statement `unarticulable`. The anchor stays a centre: a statement far from it is kept if it can be articulated with it.

**The calls**, each with a structured answer:
1. **Shown in the statement?** From the anchor and the statement alone, without the article: with the article in view, the model reads the article's link into the statement. If yes, the statement is `explicit`, and nothing else runs.
2. **Articulation.** With the anchor, the title, the main point and the excerpts that rephrasing and validation used, the model says what the statement is about, quotes the words of the title or excerpts that state the connection, if any, and writes the connection in one or two short sentences, as a fact about the subject, never as the actor's view or reason. The main point orients it; quotes count only if found in the title or the excerpts.
3. **Check.** A second call answers `already_shown`, `substantive`, `shallow` or `invalid`. Shallow: generic, speculative, a category in disguise, reaching the topic only through the anchor's own words, not reaching it at all, or asserting facts the excerpts don't state. Invalid: a shared word or name only, the article mentioning the topic elsewhere, a metaphor, an error. In doubt, shallow.
4. **One revision.** A shallow or invalid connection is written once more, with the check's reason, and checked again. Still not substantive, or none found: `unarticulable`.

Generate-then-check is the same pattern as rephrasing then validation: a single call asked to judge and write at once did much worse.

**Flagged, not dropped.** An unarticulable statement stays valid and in the output; whether it is dropped, and where, is decided later. When a call fails, the statement keeps no articulation, the error is listed, and the document is `partial`.

**Cost:** two calls for an explicit statement, up to six for the others: about 2 seconds per valid statement on the default profile.

**Known limits.** Telling `text` from `general_knowledge` by the quote isn't reliable. Links through a shared word still pass now and then. A few explicit statements still get a connection. The connection and the quote can hold the source's wording, as the report does: they are not paraphrased.

`--no-articulation`, or `articulation=False` in Python, turns the step off when an anchor is given. The output records whether it ran in `provenance.articulation`.

### Time

On an Apple M5 Pro laptop with LM Studio, the default profile takes about 4 seconds per 1,000 characters: about 12 minutes for the 30 test articles, which total 180,000 characters. Articulation, with a topic anchor, adds about 2 seconds per valid statement. Qwen3.5 9B takes more than twice as long, and `qwen3.8-27b` takes about nine times as long.

## Output

Each document's output is a JSON object, described by the JSON Schema [`src/karaage/schemas/output.schema.json`](src/karaage/schemas/output.schema.json). Every field is always present; empty lists and `null` stand for absent values.
[`tests/recordings/qwen3.6-35b-a3b/expected/26.json`](tests/recordings/qwen3.6-35b-a3b/expected/26.json) is an example, without the provenance fields that change from run to run.

| Field | Content |
| --- | --- |
| `document_id` | The input id, as a string. |
| `status` | `ok`, `partial` or `failed` (see below). |
| `errors` | What failed: `{"step", "excerpt", "statement", "message", "answer"}`, with `excerpt` (numbered from 1, as in the report) or `statement` saying which part, when only part of a step failed. `answer` is the model's answer that the error was raised on, for an answer that is cut off, empty or doesn't match the schema: `{"content", "finish_reason", "usage", "provider"}`, with `provider` on OpenRouter. When a rephrasing batch fails, the error of each of its statements holds the batch's answer. It is `null` for other errors, such as an HTTP error from the backend. Like the HTML report, it can hold the source's wording. The report doesn't show it. |
| `warnings` | Input or results that look wrong: `{"code", "message"}`, with the codes `text-not-nfc`, `text-has-carriage-return` and `text-not-english` about the text, and `actor-name-not-in-text` when an actor's canonical name does not occur in the text (ignoring case and spacing). Karaage runs anyway, and keeps the name as the model gave it. |
| `text_length`, `text_sha256` | Length of the text in Unicode code points, and SHA-256 of its UTF-8 bytes, to detect a later change to the text. |
| `main_point` | One sentence stating the central argument of the text. |
| `main_point_method` | `single`, or `chunked` when the text did not fit the model's context: its parts were summarised, and the summaries combined. |
| `attribution_splits` | Where attribution cut the text in parts, each attributed on its own with the actors merged by name, in text order: `{"reason", "char_offset", "error"}`. The reason is `context` when the part would not fit the model's context, or `unusable-answer` when its answer was cut off, empty or invalid, with the error. `char_offset` is where the second part starts. Near a cut, a pronoun or a short name may not be linked to an actor named in the other part. Empty when the text was attributed in one call. |
| `actors` | The actors quoted or cited (*inferred actors*, in the snapshot specification's terms): `canonical_name` (without a leading "The", except for a person), `aliases`: the other names the text uses for the actor (spellings, short forms, a surname alone, acronyms), `descriptions`: the roles, titles and affiliations the text gives it, which don't identify it, `kind` (`person`, `organisation`, or `null`), `named`: `false` for a source the text only describes (below), and `spans`: the text attributed to the actor, as sorted `[start, end]` pairs in code points, end excluded. Spans of different actors don't overlap, and text in no span is the text's own voice (`base_author`). |
| `statements` | Every statement extracted, rejected ones included (below). |
| `provenance` | Karaage version and commit, profile and its settings, backend, model and its build, whether the narrator's statements were extracted (`narrator_statements`), the topic anchor (`topic_anchor`), whether the statements were articulated with it (`articulation`), `inferred_at` (UTC, `YYYY-MM-DDTHH:MM:SSZ`), and the duration of each step. |

Each statement has:
- `id`: `<document_id>-s<n>`, numbered from 1 in extraction order;
- `actor`: the actor's canonical name, or `base_author` for the text's own voice, only when the narrator's statements were asked for. `actor_aliases` lists the canonical name, then the aliases, without the descriptions;
- `text`: the statement, rephrased to stand alone, or `null` if rephrasing failed. Karaage writes no shorter version since 2.0.0 (#82);
- `char_start` and `char_end`: the offsets of the excerpt the statement comes from, in code points, end excluded;
- `valid` and `rejection_reason`: `validation error`, `rephrasing error`, `not found in source text` or `wrong actor attribution`;
- `articulation`: how the statement connects to the topic anchor (see [Articulation](#articulation)): `category` (`explicit`, `text`, `general_knowledge` or `unarticulable`), `connection` (`null` unless `text` or `general_knowledge`), `quote` (the source's words that state it, `null` unless `text`), and `attempts`, each connection written with the check's `verdict` and `reason`. `null` when articulation didn't run, for a rejected statement, and when its call failed;
- `diagnostics`: the validator's answers, `in_text` and `actor_correct`. The measures of the distance from the excerpt, and the paraphrase's, went with paraphrasing in 3.0.0.

**Status:**
- `ok`: every step ran without error. A document with no statements can be `ok`.
- `partial`: every step ran, but some excerpts or statements failed, and statements may be missing.
- `failed`: a step failed as a whole. There are no actors, statements or main point, but the output is still written, with the error.

**HTML report:** with `--report`, or `html_path` in `save()`, a page per document showing each step's result, for checking by hand. It follows the pipeline's conventions for monitoring reports (`pipeline` README, "Monitoring reports"), in their shared style ([obs-report-style](https://github.com/echo-observatory/obs-report-style)): an outline of the page beside it, and sortable tables. It opens offline: it loads the style's stylesheet and script from `assets/` next to it, which `save()` writes there. `RunResult.html_report` holds the page alone, which needs that folder beside it.
- Each step's section opens with its method, then shows its result. The step sections name a statement `s<n>`, the end of its id.
- A last section, Statements, gives the statements as the output does, each under its id as an anchor (`19.html#19-s2`), with the excerpt its offsets point to. Each step's section is anchored by its name (`19.html#attribution`), and each excerpt by its number (`19.html#excerpt-2`).
- With `karaage run`, the page links to the run's overview, `index.html`. It is built from the outputs of the input's documents once the run ends, so that it covers a resumed run. It has the run's settings, the steps' method, the figures (documents by status, actors, statements kept and rejected by reason, articulations, errors, warnings, time by step), a table of every document linking to its page, every error and warning, and the outputs made by another version, profile or setting.

### Snapshot bundles

Karaage outputs are meant to go into snapshot bundles (specification 1.0, in `obs-corpus-snapshot`). Karaage doesn't assemble bundles; a bundle builder does, with this mapping for `inferred_statements`, one row per valid statement:

| Snapshot field | Karaage field |
| --- | --- |
| `id` | `statements[].id` |
| `source_document_id` | `document_id` |
| `text` | `statements[].text` |
| `char_start`, `char_end` | `statements[].char_start`, `statements[].char_end` |
| `source_text_length` | `text_length` |
| `raw_actor_aliases` | `statements[].actor_aliases` |
| `inferred_at` | `provenance.inferred_at` |
| `inference_tool`, `inference_version` | `provenance.tool`, `provenance.version` |
| `inference_profile` (flex field) | `provenance.profile` |

`main_point` goes into `source_documents`, and the HTML report under `monitoring/`, with the run's overview as `monitoring/index.html` and the `assets/` folder beside them, so that the pages' links still work there. Specification 2.0, in preparation, moves them to `reports/statements/`, where `snapshot.reports` links each document and statement to its page by a template (`tests/test_snapshot.py` builds such a bundle). Specification 1.0 has no field for `articulation` yet (obs-corpus-snapshot): claim inference is to use it for its claims' contexts (obs-claim-builder#7). The profile settings go under `snapshot.statement_inference` in the descriptor.
Karaage's actors are not reconciled, so they don't fill `inferred_actors`. [`tests/test_snapshot.py`](tests/test_snapshot.py) builds a valid bundle from the test dataset this way.

## Versions

Versions are `MAJOR.MINOR.PATCH`, and every output records the version and the git commit that made it.
- **MAJOR:** the output format breaks.
- **MINOR:** anything that can change the statements: code, prompts, parameters, shipped profiles, models, dependencies.
- **PATCH:** no change to the output.

A released version is never changed: a fix is a new version.
The version comes from git tags: `1.1.0` on tag `v1.1.0`, and development versions such as `1.1.1.dev3+g1a2b3c4` in between. `karaage --version` prints it.
Before 1.1.0, development versions read `1.1.0.devN+g…`, counted from the tag `start-1.1.0.dev0`, which marks the start of the restructuring and is not a release.

Releases are made by [`.github/workflows/release.yml`](.github/workflows/release.yml) when a `v*` tag is pushed on `main`. It runs the tests, builds the package, exports the requirements file and creates a draft release. The maintainer then attaches the reference run, made live with the default profile on the seven test articles whose responses the tests record, and publishes the release ([`COMMIT_CHECKLIST.md`](COMMIT_CHECKLIST.md)).

## Development

[`AGENTS.md`](AGENTS.md) holds the conventions for working on this repo, and [`docs/design-1.1.0.md`](docs/design-1.1.0.md) the decisions behind 1.1.0, and the changes made to them since.

### Tests

```bash
uv run pytest
```

The tests need the models (`uv run karaage download-models`) but no LLM: they replay LLM responses recorded on seven short articles of the test dataset (two of them also with the topic anchor in `tests/topic-anchor.jsonl`, written with `obs-topic-anchor` for the dataset, then rewritten), stored in `tests/recordings/`, and compare each article's output with the recorded one. They check that a change to the code doesn't change the outputs unexpectedly; the quality of the outputs is measured by the evals (`echo-observatory/evals`). GitHub Actions runs them on every pull request.

Recording and replaying belong to the test suite, which reads `KARAAGE_LLM_MODE` from the shell. `karaage run` and `karaage.setup()` always call the LLM, whatever the environment or a `.env` file says.

After a change to prompts, schemas, output limits or the default profile, record again, with the profile's model loaded in LM Studio. It takes a few minutes:

```bash
KARAAGE_LLM_MODE=record uv run pytest tests/test_articles.py
```

Each article's responses are in one file, `tests/recordings/qwen3.6-35b-a3b/<id>.json`, rewritten from scratch when the article is recorded again; `"tests/test_articles.py::test_article[26]"` records article 26 alone.
Then check the changed outputs in `tests/recordings/qwen3.6-35b-a3b/expected/` before committing them. A change to the method is also checked by a human on the HTML reports of the test articles.

A change to the output alone, which sends no new request to the LLM, needs no recording: `KARAAGE_UPDATE_EXPECTED=1 uv run pytest tests/test_articles.py` rewrites the expected outputs from a replay.

`tests/test_snapshot.py` converts the outputs into a snapshot bundle and checks it with the snapshot validator. The validator is private: clone `obs-corpus-snapshot` next to this repo, then run `uv run --with ../obs-corpus-snapshot pytest`. Without it, and in GitHub Actions, the test is skipped.

## Test dataset

`data/test-datasets/wikinews-piracy-30/` holds 30 English Wikinews articles about piracy, file sharing and DRM, under CC BY 2.5 or in the public domain.
See its README for sources, licences and attribution. Its canonical home is `echo-observatory/obs-test-datasets`.

## Licence

Karaage is free software: you can redistribute it and modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License or (at your option) any later version. See [`LICENSE`](LICENSE). Copyright © 2026 the obs-karaage authors.

- The test dataset has its own licences: see its README.
