import logging
import re
import html as html_lib
from tqdm import tqdm
from typing import Literal
from pydantic import BaseModel, Field
from sentence_transformers import util
from karaage import llm

log = logging.getLogger(__name__)

# Step-level configuration
ROUGE2_THRESHOLD = 0.3
# Names and figures don't count in the ROUGE-2 precision that decides paraphrasing (#91). The point
# is that statements never quote their source, and that we can show it: the measure is about the
# source's phrasing, while names and figures are facts that can't be reworded. A word is a name or a
# figure when spaCy tags it as part of a named entity (any of en_core_web_md's labels: people,
# organisations, places, nationalities, laws, works, events, products, dates, times, numbers, amounts,
# percentages, quantities), or as a proper noun or a number. Bigrams holding one count neither as
# shared nor in the total. The precision over all words is reported too, as `rouge2_precision_all`.
NAME_OR_FIGURE_POS = {"PROPN", "NUM"}
# Nor may a statement copy MAX_COPIED_WORDS ordinary words or more in a row from its excerpt, names
# and figures not counted: the most direct evidence that statements are never quotes (#91).
MAX_COPIED_WORDS = 8
# The components that tag entities and parts of speech; the parsers are not needed.
_TAGGING_ONLY = ("parser", "benepar", "lemmatizer")
TARGET_COSINE = 0.75
MAX_ITERATIONS = 2
# Output limit: the schema allows 800 characters, which take fewer than 400 tokens.
# A model caught in a loop then fails within that, not after the whole context (#49).
MAX_TOKENS = 1_000

PARAPHRASE_SYSTEM = (
    "You are a precise paraphrasing assistant. Rewrite the given statement using "
    "completely different vocabulary and sentence structure while preserving every "
    "fact, number, proper noun, and the exact same meaning. Do not add or remove "
    "any information. Prefer simple, direct sentence structures over elaborate ones, "
    "even if this means breaking complex ideas into shorter sentences. "
    "Where technical or domain-specific terms are used in the source "
    "(e.g. \"bottom trawling\", \"ecological integrity\", \"biomass\"), "
    "retain these keywords as they carry precise meaning — but restructure the "
    "sentences around them rather than preserving the original phrasing."
)


# Whether a paraphrase keeps the meaning of the rephrased statement (#93). Embeddings and inference models
# accept a possibility turned into a fact once everything is reworded; a narrow question to the LLM catches it.
MEANING_CHECK_SYSTEM = (
    "You compare a statement A with a rewrite B, which uses other words on purpose. Synonyms, near-synonyms, "
    "a different sentence structure and small shifts in tone are expected and fine. "
    "Answer 'no' only for a change in what is claimed that a careful reader would notice: "
    "B presents as certain what A presents as possible, expected, hoped for or aimed at (or the reverse); "
    "B drops or changes a condition; B changes a number, a date or a limit (for example 'as few as three' into "
    "'at least three'); B adds or drops a fact; or B attributes the statement to someone. "
    "Watch the verbs that carry certainty: 'could pay for itself' rewritten as 'allows it to recoup', 'would marry' "
    "as 'plans to wed', 'aims to' as 'will', or 'may harm' as 'harms' all present a possibility as a fact. "
    "Say first what B changes in what is claimed, or 'none', then answer."
)
MAX_TOKENS_MEANING = 400   # the longest answer the schema allows, with its JSON


class MeaningCheck(BaseModel):
    difference: str = Field(description="What B changes in what is claimed, in a few words, or 'none'.", max_length=300)
    same_meaning: Literal["yes", "no"]


def check_meaning(original: str, candidate: str) -> MeaningCheck:
    """Whether `candidate` claims exactly what `original` claims (#93)."""
    return llm.complete_model(MEANING_CHECK_SYSTEM, f"A: {original}\n\nB: {candidate}", MeaningCheck,
                              max_tokens=MAX_TOKENS_MEANING)


class ParaphraseResult(BaseModel):
    rephrased_statement: str = Field(
        description="Rewritten statement with different vocabulary and structure, identical meaning.",
        max_length=800,
    )


def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())


def bigrams(tokens):
    return list(zip(tokens, tokens[1:]))


def rouge2_precision(rephrased, excerpt):
    rep_bigrams = bigrams(tokenize(rephrased))
    if not rep_bigrams:
        return 0.0
    excerpt_bigram_set = set(bigrams(tokenize(excerpt)))
    matches = sum(1 for b in rep_bigrams if b in excerpt_bigram_set)
    return matches / len(rep_bigrams)


class PhrasingOverlap:
    """ROUGE-2 precision of a text against its excerpt, not counting names and figures (#91).
    Tags each text once with `nlp`, a spaCy pipeline with an entity recogniser and a tagger."""

    def __init__(self, nlp):
        self.nlp = nlp
        self._words = {}

    def words(self, text) -> list[tuple[str, bool]]:
        """The words of `text`, as `tokenize` splits them, each with whether it is a name or a figure."""
        if text not in self._words:
            with self.nlp.select_pipes(disable=[p for p in _TAGGING_ONLY if p in self.nlp.pipe_names]):
                doc = self.nlp(text)
            self._words[text] = [(w, bool(t.ent_type_) or t.pos_ in NAME_OR_FIGURE_POS or t.like_num)
                                 for t in doc for w in tokenize(t.text)]
        return self._words[text]

    def __call__(self, text, excerpt) -> float:
        words = self.words(text)
        counted = [(a, b) for (a, fa), (b, fb) in zip(words, words[1:]) if not (fa or fb)]
        if not counted:
            return 0.0
        excerpt_words = [w for w, _ in self.words(excerpt)]
        excerpt_bigrams = set(zip(excerpt_words, excerpt_words[1:]))
        return sum(1 for b in counted if b in excerpt_bigrams) / len(counted)

    def copied_run(self, text, excerpt) -> tuple[int, str]:
        """The longest stretch of `text` copied word for word from `excerpt`: how many ordinary words
        it holds (names and figures not counted), and the stretch itself."""
        words = self.words(text)
        source = " " + " ".join(w for w, _ in self.words(excerpt)) + " "
        best, i = (0, ""), 0
        while i < len(words):
            end = None
            for j in range(i + 1, len(words) + 1):
                if " " + " ".join(w for w, _ in words[i:j]) + " " not in source:
                    break
                end = j
            if end is None:
                i += 1
                continue
            ordinary = sum(1 for _, fact in words[i:end] if not fact)
            if ordinary > best[0]:
                best = (ordinary, " ".join(w for w, _ in words[i:end]))
            i = end
        return best

    def measure(self, text, excerpt) -> dict:
        """Both measures that decide, and the precision over all words, which is reported only."""
        run, stretch = self.copied_run(text, excerpt)
        return {"rouge2": round(self(text, excerpt), 4), "rouge2_all": round(rouge2_precision(text, excerpt), 4),
                "copied_run": run, "copied_stretch": stretch}


def too_close(m: dict) -> bool:
    """Whether a text measured by `PhrasingOverlap.measure` is too close to its source (#91)."""
    return m["rouge2"] > ROUGE2_THRESHOLD or m["copied_run"] >= MAX_COPIED_WORDS


def compute_rouge2_scores(statements: list, overlap: PhrasingOverlap) -> list[dict]:
    """Measure each rephrased statement against its excerpt, as `rephrased_overlap`."""
    for s in statements:
        if 'rephrased_statement' in s:
            s['rephrased_overlap'] = overlap.measure(s['rephrased_statement'], s['excerpt'])
    return statements


def cosine_similarity(source, candidate, sim_model) -> float:
    emb1 = sim_model.encode(source, convert_to_tensor=True)
    emb2 = sim_model.encode(candidate, convert_to_tensor=True)
    return util.cos_sim(emb1, emb2).item()


def _paraphrase_text(text, initial, excerpt, sim_model, overlap, schema, label="A text", attempts=None):
    """Paraphrase `text`, measured `initial` against `excerpt`. An attempt succeeds when it is no longer
    too close to the source, its cosine to `text` is at least TARGET_COSINE, and the meaning check finds
    it claims the same (#93). Returns the paraphrase, its cosine, its measures and its meaning check, or
    None when no attempt keeps the meaning: then the statement keeps its rephrased version. When some
    attempts keep the meaning but none is far enough from the source, the least close is returned.
    Every attempt is appended to `attempts`, with its measures and the meaning check's verdict, for the report.
    `label` names the statement in the debug log."""
    best = None
    prompt = (
        "Rewrite this statement using completely different vocabulary and sentence "
        f"structure, while preserving every fact and the exact same meaning:\n\n{text}"
    )

    def closeness(m):
        return (too_close(m), m["copied_run"] >= MAX_COPIED_WORDS, m["rouge2"])

    for i in range(MAX_ITERATIONS):
        result = llm.complete_model(PARAPHRASE_SYSTEM, prompt, schema, max_tokens=MAX_TOKENS)
        candidate = result.rephrased_statement
        cosine = cosine_similarity(text, candidate, sim_model)
        m = overlap.measure(candidate, excerpt)
        meaning = check_meaning(text, candidate)
        keeps_meaning = cosine >= TARGET_COSINE and meaning.same_meaning == "yes"
        ok = keeps_meaning and not too_close(m)
        if attempts is not None:
            attempts.append({"text": candidate, "cosine": round(cosine, 4), "overlap": m, "meaning": meaning.model_dump()})
        log.debug("%s (ROUGE-2 %.4f, copied run %d), attempt %d: cosine %.3f, same meaning %s, ROUGE-2 %.4f, "
                  "copied run %d, %s", label, initial["rouge2"], initial["copied_run"], i + 1, cosine,
                  meaning.same_meaning, m["rouge2"], m["copied_run"], "ok" if ok else "fail")
        if ok:
            return candidate, cosine, m, meaning
        if keeps_meaning and (best is None or closeness(m) < closeness(best[2])):
            best = (candidate, cosine, m, meaning)

        feedback = []
        if cosine < TARGET_COSINE:
            feedback.append("The meaning has drifted. Preserve all the original facts and framing exactly.")
        if meaning.same_meaning == "no":
            feedback.append(f"It changes what is claimed: {meaning.difference} Keep exactly what the original "
                            "claims, with the same certainty, conditions and numbers.")
        if m["rouge2"] > ROUGE2_THRESHOLD:
            feedback.append(
                f"Too many phrases are shared with the source text ({m['rouge2']:.0%} bigram overlap). "
                "Use entirely different sentence structures and word choices."
            )
        if m["copied_run"] >= MAX_COPIED_WORDS:
            feedback.append(f'It copies the source word for word: "{m["copied_stretch"]}". Reword this passage.')

        prompt = (
            f"Your last attempt failed. Feedback: {' '.join(feedback)}\n\n"
            f"Original (meaning to preserve): {text}\n"
            f"Previous attempt: {candidate}\n\n"
            "Try again with a fresh approach."
        )

    return best


def paraphrase_statements(statements: list, sim_model, overlap: PhrasingOverlap) -> list[dict]:
    """Paraphrase each rephrased statement too close to its excerpt (`too_close`). A statement whose
    attempts all change its meaning keeps its rephrased version, marked `paraphrase_failed`."""
    flagged = [s for s in statements if 'rephrased_overlap' in s and too_close(s['rephrased_overlap'])]
    for s in tqdm(flagged, desc="Paraphrasing statements"):
        s['paraphrase_attempts'] = []
        found = _paraphrase_text(
            s['rephrased_statement'], s['rephrased_overlap'], s['excerpt'], sim_model, overlap, ParaphraseResult,
            f"Statement {s['id']}", s['paraphrase_attempts'],
        )
        if found is None:
            s['paraphrase_failed'] = True
            continue
        candidate, cosine, m, meaning = found
        s['paraphrased_statement'] = candidate
        s['paraphrased_overlap'] = m
        s['paraphrased_cosine_rephrased'] = round(cosine, 4)
        s['paraphrased_meaning'] = meaning.model_dump()
    return statements


def record_final_versions(statements: list) -> list[dict]:
    """Record whether each statement was paraphrased, and its final version, which validation and
    the output read: `final_text` and its measures against the excerpt, `final_overlap` (None for a
    statement whose rephrasing failed). The version from before paraphrasing stays, for the report."""
    for s in statements:
        s['paraphrased'] = 'paraphrased_statement' in s
        if s['paraphrased']:
            s['final_text'], s['final_overlap'] = s['paraphrased_statement'], s['paraphrased_overlap']
        else:
            s['final_text'], s['final_overlap'] = s.get('rephrased_statement'), s.get('rephrased_overlap')
    return statements


def step_6_paraphrase(rephrased_statements, sim_model, nlp, enabled=True):
    """Paraphrase the statements too close to their excerpt's wording. `nlp` is the spaCy pipeline
    that finds names and figures, which the measure leaves out.

    With `enabled` false (`karaage run --no-paraphrase`), the ROUGE-2 scores are still
    computed, for the output's diagnostics, but nothing is paraphrased.
    """
    overlap = PhrasingOverlap(nlp)
    statements = compute_rouge2_scores(rephrased_statements, overlap)
    if enabled:
        paraphrase_statements(statements, sim_model, overlap)
    record_final_versions(statements)
    html = paraphrasing_monitoring_html(statements) if enabled else paraphrasing_off_html(statements)
    return statements, html


MEASURES_HTML = (
    "<p>Statements must never be quotes of their source. Each one is measured against its excerpt in two ways, "
    "and is <b>too close to the source</b> when either measure crosses its threshold:</p>"
    "<ul>"
    "<li><b>Shared word pairs</b> (ROUGE-2 precision): the share of the statement's pairs of consecutive words "
    f"that also occur in the excerpt. Too close above {ROUGE2_THRESHOLD:.2f}.</li>"
    "<li><b>Longest copied stretch</b>: the most words the statement copies in a row from the excerpt. "
    f"Too close at {MAX_COPIED_WORDS} words or more.</li>"
    "</ul>"
    "<p>Both leave out names and figures: words that spaCy (<code>en_core_web_md</code>) tags as part of a named "
    "entity (people, organisations, places, nationalities, laws, works, events, products, dates, times, numbers, "
    "amounts, percentages, quantities), as a proper noun or as a number. They are facts, which can't be reworded; "
    "the measures are about the source's phrasing. Shared word pairs over all words, names and figures included, "
    "are reported too, but don't decide.</p>"
)


def _measures(m: dict | None) -> str:
    if not m:
        return ""
    stretch = f" (“{html_lib.escape(m['copied_stretch'])}”)" if m["copied_run"] else ""
    return (f"shared word pairs {m['rouge2']:.2f} (all words: {m['rouge2_all']:.2f}), "
            f"longest copied stretch {m['copied_run']} ordinary word{'s' if m['copied_run'] != 1 else ''}{stretch}")


def _summary_html(statements: list, paraphrasing_on: bool) -> str:
    """The distance of each statement's final version from its excerpt, in one table."""
    measured = [s for s in statements if s.get('final_overlap')]
    if not measured:
        return "<p><em>No statement to measure.</em></p>"
    close = [s for s in measured if too_close(s['final_overlap'])]
    paraphrased = sum(1 for s in measured if s.get('paraphrased'))
    rows = []
    for s in measured:
        m = s['final_overlap']
        flag = "<b style='color:red'>too close</b>" if too_close(m) else "ok"
        rows.append(
            f"<tr><td><code>{s['id']}</code></td><td>{m['rouge2']:.2f}</td><td>{m['rouge2_all']:.2f}</td>"
            f"<td>{m['copied_run']}</td>"
            f"<td>{'yes' if s.get('paraphrased') else 'failed: changed the meaning' if s.get('paraphrase_failed') else 'no'}</td>"
            f"<td>{flag}</td></tr>"
        )
    if not close:
        verdict = "none is still too close."
    else:
        one = len(close) == 1
        verdict = (f"{len(close)} {'is' if one else 'are'} still too close"
                   + ((", and validation rejects it." if one else ", and validation rejects them.") if paraphrasing_on
                      else ("; with paraphrasing off, it is kept." if one else "; with paraphrasing off, they are kept.")))
    return (
        f"<p><b>Distance from the source.</b> {len(measured)} statement{'s' if len(measured) != 1 else ''} measured, "
        f"{paraphrased} paraphrased; in their final version, {verdict} "
        f"Highest shared word pairs: {max(s['final_overlap']['rouge2'] for s in measured):.2f}. "
        f"Longest copied stretch: {max(s['final_overlap']['copied_run'] for s in measured)} ordinary words.</p>"
        "<table><tr><th>Statement</th><th>Shared word pairs</th><th>All words</th>"
        "<th>Longest copied stretch (ordinary words)</th><th>Paraphrased</th><th></th></tr>"
        + "".join(rows) + "</table>"
    )


def paraphrasing_off_html(statements: list) -> str:
    """Return paraphrasing_content for the monitoring report of a run without paraphrasing."""
    return (
        "<p><em>Paraphrasing was turned off for this run. Statements keep the wording of the rephrasing step, "
        "and validation does not reject those too close to their excerpt. They are still measured.</em></p>"
        f"\n<article><h3>Method</h3>{MEASURES_HTML}</article>\n"
        + _summary_html(statements, paraphrasing_on=False)
    )


def paraphrasing_monitoring_html(statements: list) -> str:
    """Return paraphrasing_content for the monitoring report."""
    embedding_model_name = llm.active().profile.embedding_model
    method_description = (
        MEASURES_HTML
        + "<p>A statement too close to the source after rephrasing is <b>paraphrased</b>, in up to "
        f"{MAX_ITERATIONS} attempts. The LLM is asked to rewrite it with different vocabulary and sentence structure "
        "while keeping every fact, number and proper noun, and the exact same meaning. An attempt succeeds when it is "
        "no longer too close and keeps the meaning, by two checks: its cosine similarity to the rephrased statement "
        f"is at least {TARGET_COSINE:.2f}, measured with <code>{embedding_model_name}</code>; and a <b>meaning check</b> "
        "by the LLM finds that it claims exactly what the rephrased statement claims, with the same certainty, "
        "conditions and numbers (a possibility must not become a fact, nor “as few as three” become “at least three”). "
        "A failed attempt gets feedback (what the meaning check found changed, the meaning has drifted, too many shared "
        "word pairs, or the stretch it copies) and the loop retries. If no attempt succeeds, the attempt least close to "
        "the source among those that keep the meaning is kept; if none keeps the meaning, the rephrased statement "
        "stays. A paraphrase that changes the meaning is never kept. Validation then rejects the statements that are "
        "still too close (“too similar to source”).</p>"
    )
    content_parts = [_summary_html(statements, paraphrasing_on=True)]
    current_excerpt_id = -1
    for entry in statements:
        if entry['excerpt_index'] != current_excerpt_id:
            current_excerpt_id = entry['excerpt_index']
            content_parts.append(
                f"<details><summary>Excerpt {entry['excerpt_index'] + 1}</summary>"
                f"<p>{html_lib.escape(entry['excerpt'])}</p></details>"
            )
        section = f"<p><code>{entry['id']}</code> "
        if 'rephrased_statement' in entry:
            section += (
                f"{html_lib.escape(entry['rephrased_statement'])}<br>"
                f"<small>{_measures(entry.get('rephrased_overlap'))}</small>"
            )
            if entry.get('paraphrased'):
                para_cos = html_lib.escape(str(entry['paraphrased_cosine_rephrased']))
                section += (
                    f"</p><p style='margin-top: 0px; padding-left: 2em; color: steelblue'>"
                    f"<strong>&gt; Paraphrase:</strong><br>{html_lib.escape(entry['paraphrased_statement'])}<br>"
                    f"<small>{_measures(entry.get('paraphrased_overlap'))}, cosine {para_cos}, "
                    "same meaning by the meaning check</small>"
                )
            elif entry.get('paraphrase_failed'):
                section += ("</p><p style='margin-top: 0px; padding-left: 2em; color: steelblue'>"
                            "<em>No paraphrase kept the meaning: the rephrased statement stays.</em>")
            if entry.get('paraphrase_attempts'):
                items = []
                for n, a in enumerate(entry['paraphrase_attempts'], 1):
                    verdict = ("same meaning" if a['meaning']['same_meaning'] == "yes"
                               else f"changes the meaning: {html_lib.escape(a['meaning']['difference'])}")
                    items.append(f"<li>{html_lib.escape(a['text'])}<br><small>{_measures(a['overlap'])}, "
                                 f"cosine {a['cosine']}; meaning check: {verdict}</small></li>")
                section += (f"<details style='padding-left: 2em'><summary><small>Paraphrasing attempts "
                            f"({len(items)})</small></summary><ol>{''.join(items)}</ol></details>")
        else:
            error = html_lib.escape(entry.get('rephrasing_error', 'unknown error'))
            section += f'<em style="color:red">[ERROR: {error}]</em>'
        section += "</p>"
        content_parts.append(section)
    return (
        f"\n<article><h3>Method</h3>{method_description}</article>\n"
        + "".join(content_parts)
        + "\n"
    )
