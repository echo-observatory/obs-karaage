"""Step 5: rephrase each extracted statement so that it is understandable in isolation.

What the step is for, and why its rules are as they are (#81):

- **The extracted statement is a seed.** Extraction works excerpt by excerpt, so that the
  statements cover the whole text instead of summing it up in a few claims at the level of
  the document, too general to be useful. Rephrasing fleshes the seed out in its context,
  the excerpts around it, into a statement that stands on its own.
- **Backdrop.** The article's main point gives the article's context. A topic anchor, when
  given (obs-topic-anchor; #88), describes the centre of the corpus's discussion. It nudges
  which part of the context to mention: the part that connects the statement to the centre.
  It never acts on what the actor claimed, and a statement far from the centre takes little
  or no context from it, rather than being tied to the topic, which would add claims. The
  anchor is a centre, not a border: statements unrelated to the topic are not dropped here.
- **Typology of claims** (a problem, a solution, expertise, blame, a problem frame, values):
  it nudges the model to make explicit the context that is useful sociologically. It can also
  lead the model to add what the actor didn't say: the two are to be balanced. The typology
  itself is expected to change.
- **Self-contained:** the core of the step. Where a statement isn't, that's where to act.
- **As the actor's own position:** for self-containment and homogeneity. Narrative framing is
  removed, so that each statement reads as stated as a fact, from the point of view of
  someone not involved in the situation.
- **No attribution inside the statement:** only to avoid "X says X says Y". Attribution is
  carried by the metadata.
- **Fidelity:** the seed is fleshed out with context, not with claims. The first rule says so;
  without it, even with no length target, the model added conclusions, evaluations or
  recommendations to about a third of the statements, and raised what the actor held possible
  to a certainty.
- **No reasoning:** LM Studio can't combine it with an answer format; without one, reasoning
  added more claims, from world knowledge and the main point, and took 40 times longer (#81).
- **Length:** no target. Sizes are evened out by claim inference downstream; a length target
  made the model pad statements with claims of its own. Only a statement growing far too
  long is to avoid.
"""

import json
import logging
import html as html_lib
from karaage.output import statement_label
from tqdm import tqdm
from pydantic import BaseModel, Field, create_model
from karaage import llm
from karaage.attribution import estimate_tokens

log = logging.getLogger(__name__)

# Step-level configuration
BATCH_SIZE = 4                # Statements per batch
EXCERPT_CONTEXT_OFFSET = 3    # Extra excerpts before/after the batch's excerpt range
ECHO_PREFIX_LENGTH = 80       # Characters of the original statement echoed back for cross-contamination detection
RESTATED_LENGTH_MAX = 800     # Hard character limit enforced via JSON schema
# Output limit per statement of a batch: the longest answer the schema allows, 880 characters
# of text plus the JSON around them, takes fewer than 400 tokens even at 2.5 characters per token.
# A model caught in a loop then fails within that, not after the whole context (#49).
MAX_TOKENS_PER_STATEMENT = 400


_PROMPT_TEMPLATE = '''You are a journalist-analyst.

Your task:
Rephrase the statement made by the specified actor in the source text so that it is fully understandable even in the absence of the original context.

You will be provided indications about where in the full text the statement is located, who the actor is, {what_is_given}

Actor statements are made by an actor. The actor is either cited in the article, or the actor is the author of the article.

Rules:
- The statement contains only what the actor's own words in their excerpt express. The context needed to understand it (who and what is meant, where, when, what a reference points to) may come from any of the excerpts. Add no conclusion, evaluation, cause, consequence or recommendation that the actor does not express; keep the actor's strength of claim: what they say may happen stays possible, and a goal stays a goal; and do not join two things the actor says by a cause or a purpose that the actor does not state.
  Context taken from the excerpts is not an addition: always name what the statement is about (the country, organisation, project, plan, event or study) when the excerpts say it.

- Rewrite the actor statement so that the source text's central claim is naturally present as a backdrop — as a shared reality that the actor's statement assumes, confirms, qualifies, challenges or draws conclusions from.
  The actor's stance toward the central claim should emerge naturally from the content and framing of the statement itself.
  Where it fits naturally, the source of the central claim may be named directly in the statement — for instance when an actor is explicitly reacting to or distancing themselves from it.
  Where it does not fit naturally, the central claim should simply function as implicit backdrop without being named.
  Where the actor is themselves the originator of the central claim — for instance the author of a report or the person making the announcement — they should reference it as their own work or decision rather than as an external source.
{anchor_rule}
- If it is the case, make it explicit that:
    - The actor is arguing that there is a problem (then what is the problem, for whom, and what is causing it?)
    - The actor is proposing a particular solution (if so, what is it, and why do they believe it will work?)
    - The actor is contributing expert knowledge (if so, what kind, and how does it bear on the central claim?)
    - The actor is assigning blame, responsibility or the capacity to solve a problem to certain other actors, institutions, technologies or events (if so, to whom or what, and in what way?)
    - The actor is adopting a particular problem frame (if so, what is the underlying concern or question?)
    - The actor is expressing adherence to specific values or commitments (if so, which and with what consequences?)
  These dimensions, if relevant, should be naturally integrated into the flow of the statement — not listed or made explicit as separate points.

- Each statement must include sufficient context to be fully self-contained and understandable in isolation. This further includes:
    - Geographic and institutional context — specify relevant countries, institutions, or roles rather than assuming the reader knows the subject
    - Situational context — briefly explain the circumstances or motivation behind the claim.
  The output must never contain underspecified references like "they", "the report", "the measures", "the experts", "the government", "the organization", "the study", etc.
  Instead, these should be replaced with more specific descriptions that make the statement understandable on its own terms.

- Write the statement as if it were the actor's own position or claim, in an assertive style rendered in third person.
  The output must never contain first-person pronouns: "I", "we", "our", "us", "my", "me". Replace them with the relevant third-person subject (e.g. "Denmark", "the sector", "the farming industry", "the government").

- Never attribute the statement to anyone inside the text. Do not name the actor, their role, or their institution — not even in passing. Do not use attribution phrases of any kind: "X argues that", "X states that", "according to X", "she contends", "the council asserts", "he warns", "she emphasizes", and all similar constructions. Attribution is handled exclusively through metadata. The statement must read as a direct assertion of the position — not as a report of someone holding it.
  Wrong: "Anna Berg, spokesperson for the farmers' association, warns that the proposed limits on nitrogen use will push small farms out of business."
  Right: "The proposed limits on nitrogen use in agriculture will push small farms out of business."

- Make the statement no longer than it needs to be to stand on its own.

- Use well-formed, everyday language, in your own wording rather than the excerpt's; keep names, figures and quoted terms.
'''

# With a topic anchor (#88), the prompt presents it and says what it is for: a nudge on which
# context to mention, never on what the actor claimed. Without one, the prompt is unchanged.
GIVEN = "and what the article's central claim is."
GIVEN_WITH_ANCHOR = ("what the article's central claim is, and the topic anchor: "
                     "a description of the centre of the discussion that the corpus of articles is about.")
ANCHOR_RULE = (
    "\n- Use the topic anchor only to choose which context to mention: among the context the excerpts give, "
    "prefer what connects the statement to the centre that the anchor describes. "
    "Take nothing from the anchor itself into the statement, and never make the statement say something about "
    "the topic that the actor does not say. "
    "A statement far from that centre takes little or no context from the anchor: never reframe it to fit.\n")

SYSTEM_PROMPT_REPHRASING = _PROMPT_TEMPLATE.format(what_is_given=GIVEN, anchor_rule="")


def system_prompt(topic_anchor: str | None = None) -> str:
    """The system prompt, with the topic anchor's rule when there is an anchor."""
    if not topic_anchor:
        return SYSTEM_PROMPT_REPHRASING
    return _PROMPT_TEMPLATE.format(what_is_given=GIVEN_WITH_ANCHOR, anchor_rule=ANCHOR_RULE)


class StatementResult(BaseModel):
    # The model copies the opening characters of the original statement before
    # rephrasing. A short prefix is enough to anchor generation to the correct
    # item and to detect cross-contamination: if the echoed prefix does not match
    # the input, the model has drifted to a neighbouring statement.
    original: str = Field(description=f"First {ECHO_PREFIX_LENGTH} characters of the original statement, copied verbatim.", max_length=ECHO_PREFIX_LENGTH)
    rephrased: str = Field(description="Self-contained rephrasing of the statement.", max_length=RESTATED_LENGTH_MAX)


def make_batch_schema(batch):
    fields = {str(s["id"]): (StatementResult, ...) for s in batch}
    return create_model("RephrasedStatementBatch", **fields)


def context_span(batch, n_excerpts: int, offset: int = EXCERPT_CONTEXT_OFFSET) -> list[int]:
    """The first and last excerpt a batch is sent with: from `offset` excerpts before its
    first statement's to `offset` after its last one's."""
    return [max(0, min(s['excerpt_index'] for s in batch) - offset),
            min(n_excerpts - 1, max(s['excerpt_index'] for s in batch) + offset)]


def excerpts_in(span: list[int], excerpts: list) -> list[dict]:
    """The excerpts of a context span, as {"id", "text"}."""
    return [{"id": i, "text": excerpts[i]['text']} for i in range(span[0], span[1] + 1)]


def plan_batches(statements: list, excerpts: list, main_point: str,
                 topic_anchor: str | None = None) -> list[tuple[list, list[int]]]:
    """The batches that rephrasing sends, each with its context span; validation sends the same.

    Batches of BATCH_SIZE statements, with EXCERPT_CONTEXT_OFFSET excerpts of context on each side.
    When the prompt is estimated not to fit the active profile's context, with the answer's
    output limit, the context narrows, down to the batch's own excerpts; then the batch is split
    in two. In a long text, consecutive statements can come from excerpts far apart, and the
    excerpts between them are all sent.
    """
    budget = llm.context_tokens()

    def fits(batch, span):
        prompt = system_prompt(topic_anchor) + make_batch_prompt(batch, excerpts, main_point, span, topic_anchor)
        return estimate_tokens(prompt) + MAX_TOKENS_PER_STATEMENT * len(batch) <= budget

    def plan(batch):
        for offset in range(EXCERPT_CONTEXT_OFFSET, -1, -1):
            span = context_span(batch, len(excerpts), offset)
            if fits(batch, span):
                if offset < EXCERPT_CONTEXT_OFFSET:
                    log.debug("Statements %s: context narrowed to %d excerpts on each side, to fit the context",
                              [s['id'] for s in batch], offset)
                return [(batch, span)]
        if len(batch) > 1:
            log.debug("Statements %s: too long for the context, split in two", [s['id'] for s in batch])
            half = len(batch) // 2
            return plan(batch[:half]) + plan(batch[half:])
        return [(batch, context_span(batch, len(excerpts), 0))]   # sent as it is: the call may fail

    batches = [statements[i:i + BATCH_SIZE] for i in range(0, len(statements), BATCH_SIZE)]
    return [planned for batch in batches for planned in plan(batch)]


def make_batch_prompt(batch, excerpts: list, main_point: str, span: list[int], topic_anchor: str | None = None) -> str:
    context_excerpts = excerpts_in(span, excerpts)
    items = {str(s["id"]): {"excerpt_id": s["excerpt_index"], "actor": s["actor"], "statement": s["statement"]} for s in batch}
    return "\n\n".join([
        f"<task>\nFor each item: copy the first {ECHO_PREFIX_LENGTH} characters of its statement field verbatim into 'original', then write the rephrasing into 'rephrased'. Process each item independently, keyed by its id (as a string). Use the excerpt_id to locate the statement within the provided excerpts.\n</task>",
        f"<central_claim>\n{main_point}\n</central_claim>",
        *([f"<topic_anchor>\n{topic_anchor}\n</topic_anchor>"] if topic_anchor else []),
        f"<excerpts>{json.dumps(context_excerpts, ensure_ascii=False, indent=2)}</excerpts>",
        f"<statements>{json.dumps(items, ensure_ascii=False, indent=2)}</statements>",
    ])


def build_statements(all_statements: list, excerpts: list) -> list[dict]:
    statements = []
    stmt_id = 0
    for entry in all_statements:
        excerpt_index = entry['excerpt_index']
        excerpt_data = excerpts[excerpt_index]
        for actor, actor_statements in entry['statements'].items():
            for statement_text in actor_statements:
                statements.append({
                    'id': stmt_id,
                    'actor': actor,
                    'statement': statement_text,
                    'excerpt_index': excerpt_index,
                    'excerpt': excerpt_data['text'],
                    'segments': excerpt_data['segments'],
                })
                stmt_id += 1
    return statements


def rephrase_statements(statements: list, excerpts: list, main_point: str,
                        topic_anchor: str | None = None) -> list[dict]:
    """Rephrase the statements in the batches of `plan_batches`. Each statement records its
    batch and the batch's context span, for validation."""
    for number, (batch, span) in enumerate(tqdm(plan_batches(statements, excerpts, main_point, topic_anchor),
                                                desc="Rephrasing batches")):
        for s in batch:
            s['batch'], s['context_span'] = number, span
        user_prompt = make_batch_prompt(batch, excerpts, main_point, span, topic_anchor)
        try:
            schema = make_batch_schema(batch)
            result = llm.complete_model(system_prompt(topic_anchor), user_prompt, schema,
                                        max_tokens=MAX_TOKENS_PER_STATEMENT * len(batch))
            rephrased = result.model_dump()
            for s in batch:
                s['rephrased_statement'] = rephrased[str(s["id"])]["rephrased"]
        except Exception as e:
            for s in batch:
                s['rephrasing_error'] = f"{type(e).__name__}: {e}"
                s['rephrasing_answer'] = llm.answer_of(e)
    n_ok  = sum(1 for s in statements if 'rephrased_statement' in s)
    n_err = sum(1 for s in statements if 'rephrasing_error'    in s)
    print(f"-> Rephrasing for {n_ok} statement{'s' if n_ok != 1 else ''} succeeded, {n_err} failed.")
    return statements

def step_5_rephrase(all_statements, excerpts, main_point, topic_anchor: str | None = None):
    statements = build_statements(all_statements, excerpts)
    rephrased_statements = rephrase_statements(statements, excerpts, main_point, topic_anchor)
    html_rephrasing_content = rephrasing_monitoring_html(rephrased_statements, main_point, topic_anchor)
    return rephrased_statements, html_rephrasing_content

def rephrasing_monitoring_html(statements: list, main_point: str, topic_anchor: str | None = None) -> str:
    """Return rephrasing_content for the monitoring report."""
    method_description = (
        "The raw statements extracted in step 4 are rephrased into self-contained, assertive sentences "
        "that can be understood in isolation, without reference to the original article. "
        "<ul>"
        f"<li><b>Batch processing.</b> Statements are sent to the LLM in batches of {BATCH_SIZE}, "
        f"each batch accompanied by a window of excerpt context ({EXCERPT_CONTEXT_OFFSET} excerpts before and after "
        "the batch's excerpt range) and the article's central claim as anchor. "
        "We want small batches to mitigate cross-contamination between batch items, "
        "but we also need batches because loading the prompt is resource-intensive "
        "on a per-claim basis. When a batch's prompt would not fit the model's context, "
        "its context narrows, then the batch is split in two.</li>"
        f"<li><b>Echo-prefix guard.</b> The model is asked to copy the first {ECHO_PREFIX_LENGTH} characters of "
        "each original statement verbatim before rephrasing. "
        "We use it as simple anchoring: mitigate model confusion about which statement is being rephrased.</li>"
        "<li><b>Rephrasing rules.</b> The model rewrites each statement so that: "
        "(0) it holds only what the actor's own words express, with the context needed to understand it, and no conclusion, evaluation, cause, consequence or recommendation of its own; "
        "(1) the central claim functions as an implicit backdrop (or explicit backdrop where the actor reacts to it directly); "
        "(2) relevant dimensions are surfaced — whether the actor identifies a problem, proposes a solution, "
        "contributes expertise, assigns blame, adopts a problem frame, or expresses values; "
        "(3) geographic, institutional, and situational context is added for self-containment; "
        "(4) the output uses third-person assertive style with no attribution phrases "
        "(<i>“X argues that…”</i>, <i>“according to X…”</i>) and no first-person pronouns.</li>"
        + ("<li><b>Topic anchor.</b> The corpus's topic anchor, a description of the centre of its discussion, "
           "is sent with each batch. It only guides which context to mention: the context that connects a "
           "statement to that centre. Nothing is taken from the anchor itself, and a statement far from the "
           "centre takes little or no context from it.</li>"
           if topic_anchor else
           "<li><b>No topic anchor.</b> None was given, so only the central claim places the statements.</li>")
        + "</ul>"
        f"Each rephrased statement is capped at {RESTATED_LENGTH_MAX} characters. Attribution is handled "
        "exclusively through metadata (i.e. from earlier attribution step)."
    )
    content_parts = []
    for entry in statements:
        if 'rephrased_statement' in entry:
            rephrased = html_lib.escape(entry['rephrased_statement'])
        else:
            error = html_lib.escape(entry.get('rephrasing_error', 'unknown error'))
            rephrased = f'<em style="color:red">[ERROR: {error}]</em>'
        content_parts.append(
            f"<p><code>{statement_label(entry)}</code> "
            f"<strong>{html_lib.escape(entry['statement'])}</strong><br>"
            f"<code>Rephrased:</code> {rephrased}<br>"
            f"— {html_lib.escape(entry['actor'])}</p>"
        )
    return (
        f"\n<article><h3>Method</h3>{method_description}</article>\n"
        f'<p><mark><strong>Central argument: </strong>{html_lib.escape(main_point)}</mark></p>\n'
        + (f'<p><mark><strong>Topic anchor: </strong>{html_lib.escape(topic_anchor)}</mark></p>\n' if topic_anchor else "")
        + "".join(content_parts)
        + "\n"
    )
