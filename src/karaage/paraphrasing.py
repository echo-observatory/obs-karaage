import logging
import re
import html as html_lib
from tqdm import tqdm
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


def compute_rouge2_scores(statements: list, overlap: PhrasingOverlap) -> list[dict]:
    """Score each rephrased statement: `rouge2_rephrased` without names and figures, which decides,
    and `rouge2_rephrased_all` over all words."""
    for s in statements:
        if 'rephrased_statement' in s:
            s['rouge2_rephrased'] = round(overlap(s['rephrased_statement'], s['excerpt']), 4)
            s['rouge2_rephrased_all'] = round(rouge2_precision(s['rephrased_statement'], s['excerpt']), 4)
    return statements


def get_metrics(source, candidate, excerpt, sim_model, overlap: PhrasingOverlap):
    emb1 = sim_model.encode(source, convert_to_tensor=True)
    emb2 = sim_model.encode(candidate, convert_to_tensor=True)
    cosine = util.cos_sim(emb1, emb2).item()
    rouge2 = overlap(candidate, excerpt)
    return cosine, rouge2


def _paraphrase_text(text, initial_rouge2, excerpt, sim_model, overlap, schema, label="A text"):
    """Paraphrase `text`; `label` names it in the debug log."""
    best_candidate = text
    best_rouge2 = initial_rouge2
    best_cosine = 1.0

    prompt = (
        "Rewrite this statement using completely different vocabulary and sentence "
        f"structure, while preserving every fact and the exact same meaning:\n\n{text}"
    )

    for i in range(MAX_ITERATIONS):
        result = llm.complete_model(PARAPHRASE_SYSTEM, prompt, schema, max_tokens=MAX_TOKENS)
        candidate = result.rephrased_statement
        cosine, rouge2 = get_metrics(text, candidate, excerpt, sim_model, overlap)

        status = "ok" if cosine >= TARGET_COSINE and rouge2 < ROUGE2_THRESHOLD else "fail"
        log.debug("%s (ROUGE-2 %.4f), attempt %d: cosine %.3f, ROUGE-2 %.4f, %s",
                  label, initial_rouge2, i + 1, cosine, rouge2, status)

        if rouge2 < best_rouge2:
            best_candidate = candidate
            best_rouge2 = rouge2
            best_cosine = cosine

        if cosine >= TARGET_COSINE and rouge2 < ROUGE2_THRESHOLD:
            return candidate, cosine, rouge2

        feedback = []
        if cosine < TARGET_COSINE:
            feedback.append("The meaning has drifted. Preserve all the original facts and framing exactly.")
        if rouge2 >= ROUGE2_THRESHOLD:
            feedback.append(
                f"Too many phrases are shared with the source text ({rouge2:.0%} bigram overlap). "
                "Use entirely different sentence structures and word choices."
            )

        prompt = (
            f"Your last attempt failed. Feedback: {' '.join(feedback)}\n\n"
            f"Original (meaning to preserve): {text}\n"
            f"Previous attempt: {candidate}\n\n"
            "Try again with a fresh approach."
        )

    return best_candidate, best_cosine, best_rouge2


def paraphrase_statements(statements: list, sim_model, overlap: PhrasingOverlap) -> list[dict]:
    """Paraphrase each rephrased statement whose ROUGE-2 precision is above the threshold."""
    flagged = [s for s in statements if s.get('rouge2_rephrased', 0) > ROUGE2_THRESHOLD]
    for s in tqdm(flagged, desc="Paraphrasing statements"):
        candidate, cosine, rouge2 = _paraphrase_text(
            s['rephrased_statement'], s['rouge2_rephrased'], s['excerpt'], sim_model, overlap, ParaphraseResult,
            f"Statement {s['id']}",
        )
        s['paraphrased_statement'] = candidate
        s['paraphrased_rouge2_rephrased'] = round(rouge2, 4)
        s['paraphrased_rouge2_all'] = round(rouge2_precision(candidate, s['excerpt']), 4)
        s['paraphrased_cosine_rephrased'] = round(cosine, 4)
    return statements


def record_final_versions(statements: list) -> list[dict]:
    """Record whether each statement was paraphrased, and its final version, which validation and
    the output read: `final_text` and its ROUGE-2 precision, `final_rouge2` without names and figures
    and `final_rouge2_all` over all words (None for a statement whose rephrasing failed). The version
    from before paraphrasing stays, for the report."""
    for s in statements:
        s['paraphrased'] = 'paraphrased_statement' in s
        if s['paraphrased']:
            s['final_text'], s['final_rouge2'] = s['paraphrased_statement'], s['paraphrased_rouge2_rephrased']
            s['final_rouge2_all'] = s['paraphrased_rouge2_all']
        else:
            s['final_text'], s['final_rouge2'] = s.get('rephrased_statement'), s.get('rouge2_rephrased')
            s['final_rouge2_all'] = s.get('rouge2_rephrased_all')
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


def paraphrasing_off_html(statements: list) -> str:
    """Return paraphrasing_content for the monitoring report of a run without paraphrasing."""
    above = sum(1 for s in statements if s.get('rouge2_rephrased', 0) > ROUGE2_THRESHOLD)
    return (
        "<p><em>Paraphrasing was turned off for this run. Statements keep the wording of the rephrasing step, "
        "and validation does not reject those too close to their excerpt's wording. "
        f"{above} statement{'s' if above != 1 else ''} of {len(statements)} "
        f"{'are' if above != 1 else 'is'} above the threshold (ROUGE-2 precision &gt; {ROUGE2_THRESHOLD:.2f}, "
        "not counting names and figures).</em></p>"
    )

def paraphrasing_monitoring_html(statements: list) -> str:
    """Return paraphrasing_content for the monitoring report."""
    embedding_model_name = llm.active().profile.embedding_model
    method_description = (
        "Rephrased statements that borrow too much wording from the source excerpt are "
        "rewritten a second time through an adversarial paraphrasing loop designed to "
        "maximise lexical distance while preserving meaning. "
        "<ul>"
        "<li><b>ROUGE-2 precision screening.</b> For every statement the bigram overlap with its source "
        "excerpt is computed, not counting bigrams that hold a name or a figure: a word that spaCy tags as part of "
        "a named entity (people, organisations, places, laws, works, dates, numbers, amounts…), a proper noun or a number. "
        "The measure is about the source's phrasing, and names and figures can't be reworded. "
        "A statement is paraphrased if it exceeds the threshold "
        "(ROUGE-2 precision &gt; 0.30); statements below it are passed through unchanged. "
        "This metric is chosen because it works for comparing a short text (the statement) "
        "to a long one (the excerpt).</li>"
        f"<li><b>Adversarial paraphrasing loop (up to {MAX_ITERATIONS} iterations).</b> The LLM is asked to "
        "rewrite the flagged statement using entirely different vocabulary and sentence structure "
        "while preserving every fact, number, proper noun, and the exact same meaning. "
        "Each candidate is evaluated against two criteria: "
        f"(1) <i>cosine similarity</i> ≥ 0.75 (semantic fidelity, measured with "
        f"<code>{embedding_model_name}</code>); "
        "(2) <i>ROUGE-2 precision</i> &lt; 0.30 (sufficient lexical distance from the excerpt). "
        "If a candidate fails, targeted feedback is returned to the model "
        "(“meaning has drifted” or “too many shared phrases”) and the loop retries. "
        "If no iteration meets both criteria, the candidate with the lowest ROUGE-2 is kept.</li>"
        "</ul>"
    )
    content_parts = []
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
            rephrased = html_lib.escape(entry['rephrased_statement'])
            r2_rep = html_lib.escape(str(entry.get('rouge2_rephrased', '')))
            r2_all = html_lib.escape(str(entry.get('rouge2_rephrased_all', '')))
            section += (
                f"{rephrased}<br>"
                f"<small><code>ROUGE-2: {r2_rep} (all words: {r2_all})</code></small>"
            )
            if entry.get('paraphrased'):
                para = html_lib.escape(entry['paraphrased_statement'])
                para_r2 = html_lib.escape(str(entry['paraphrased_rouge2_rephrased']))
                para_r2_all = html_lib.escape(str(entry['paraphrased_rouge2_all']))
                para_cos = html_lib.escape(str(entry['paraphrased_cosine_rephrased']))
                section += (
                    f"</p><p style='margin-top: 0px; padding-left: 2em; color: steelblue'>"
                    f"<strong>&gt; Adversarial paraphrase:</strong><br>{para}<br>"
                    f"<small><code>ROUGE-2: {para_r2} (all words: {para_r2_all}), Cosine: {para_cos}</code></small>"
                )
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
