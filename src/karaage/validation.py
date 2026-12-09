import html as html_lib
import json
from pydantic import BaseModel, create_model
from typing import Literal
from karaage import llm
from karaage.paraphrasing import too_close
from karaage.rephrasing import excerpts_in

# Output limit per statement of a batch: its answer is its id and two enum values, under 40 tokens.
# A model caught in a loop then fails within that, not after the whole context (#49).
MAX_TOKENS_PER_STATEMENT = 100


class StatementValidation(BaseModel):
    in_text: Literal["yes", "uncertain", "no"]
    actor_correct: Literal["yes", "uncertain", "no"]


SYSTEM_PROMPT_VALIDATION = """You are validating statements extracted from a news article.
Each statement was rewritten to stand on its own, from its excerpt and the excerpts around it.
For each statement you receive the id of the excerpt it comes from, the statement, and the actor it is attributed to. The excerpts are given with their ids.

Respond for each statement, keyed by its id (as a string), with:
- in_text: whether the statement's content is represented in the excerpts ("yes", "uncertain", or "no"). What the statement says the actor holds must be in its own excerpt; the context it gives (who, where, when, what a reference points to) may come from any of the excerpts.
- actor_correct: whether the statement is correctly attributed to the stated actor ("yes", "uncertain", or "no")

"base_author" means the article's narrator/journalist, not a quoted source."""


def make_batch_schema(batch):
    fields = {str(s["id"]): (StatementValidation, ...) for s in batch}
    return create_model("StatementValidationBatch", **fields)


def make_batch_prompt(batch, excerpts: list) -> str:
    """The batch's statements, in their final version, with the excerpts that rephrasing gave them."""
    items = {str(s["id"]): {"excerpt_id": s["excerpt_index"], "actor": s["actor"], "statement": s["final_text"]}
             for s in batch}
    return "\n\n".join([
        f"<excerpts>{json.dumps(excerpts_in(batch[0]['context_span'], excerpts), ensure_ascii=False, indent=2)}</excerpts>",
        f"<statements>{json.dumps(items, ensure_ascii=False, indent=2)}</statements>",
    ])


def run_validation(statements: list, excerpts: list) -> list[dict]:
    """Ask whether each statement is grounded in the text and rightly attributed, in the batches
    of rephrasing, with the same context (#82): the statement may take context from it. Each
    statement carries its batch and context span from rephrasing."""
    validated = []
    failed_ids = []
    batches = {}
    for s in statements:
        batches.setdefault(s["batch"], []).append(s)
    for batch in batches.values():
        # A failed rephrasing batch leaves nothing to validate: validate_statement rejects
        # its statements as rephrasing errors.
        to_check = [s for s in batch if "rephrasing_error" not in s]
        verdicts, failure = {}, None
        if to_check:
            try:
                result = llm.complete_model(SYSTEM_PROMPT_VALIDATION, make_batch_prompt(to_check, excerpts),
                                            make_batch_schema(to_check),
                                            max_tokens=MAX_TOKENS_PER_STATEMENT * len(to_check))
                verdicts = result.model_dump()
            except Exception as e:
                failure = e
                print(f"  ⚠️  Validation failed for statements {[s['id'] for s in to_check]}: {e}")
        for s in batch:
            if "rephrasing_error" in s:
                validated.append({**s, "in_text": None, "actor_correct": None})
            elif failure is not None:
                validated.append({**s, "validation_error": f"{type(failure).__name__}: {failure}",
                                  "validation_answer": llm.answer_of(failure), "in_text": None, "actor_correct": None})
                failed_ids.append(s["id"])
            else:
                verdict = verdicts[str(s["id"])]
                validated.append({**s, "in_text": verdict["in_text"], "actor_correct": verdict["actor_correct"]})
    if failed_ids:
        print(f"  ⚠️  {len(failed_ids)} statement{'s' if len(failed_ids) != 1 else ''} could not be validated (IDs: {failed_ids}) — they stay in the output, rejected.")
    return validated


# Validation criteria (applied in priority order — first match wins)
#   0. Validation error: the LLM call itself failed
#   1. Rephrasing error: rephrased_statement is an empty string
#   2. Too similar to source: still too close to its excerpt after paraphrasing (paraphrasing.too_close)
#   3. Not in text: LLM judged the statement not grounded in the excerpt
#   4. Wrong actor: LLM judged the attribution incorrect

def validate_statement(s, check_similarity=True):
    """Whether a statement is kept, and why not. `check_similarity` is off when paraphrasing is."""
    if s.get("validation_error"):
        return False, "validation error"
    if not s.get("rephrased_statement", "").strip():
        return False, "rephrasing error"
    if check_similarity and s.get("final_overlap") and too_close(s["final_overlap"]):
        return False, "too similar to source"
    if s.get("in_text") != "yes":
        return False, "not found in source text"
    if s.get("actor_correct") == "no":
        return False, "wrong actor attribution"
    return True, None


def apply_validation_filter(validated_statements: list, check_similarity=True) -> list[dict]:
    for s in validated_statements:
        s["valid"], s["invalid_reason"] = validate_statement(s, check_similarity)
    valid_count = sum(1 for s in validated_statements if s["valid"])
    invalid_count = len(validated_statements) - valid_count
    print(f"📦 {valid_count} statement{'s' if valid_count != 1 else ''} retained ({invalid_count} candidate{'s' if invalid_count != 1 else ''} rejected)")
    return validated_statements

def step_7_validate(paraphrased_statements, excerpts, check_similarity=True):
    validated_statements = run_validation(paraphrased_statements, excerpts)
    filtered_statements = apply_validation_filter(validated_statements, check_similarity)
    html_validation_content = validation_monitoring_html(filtered_statements, check_similarity)
    return filtered_statements, html_validation_content

def validation_monitoring_html(validated_statements: list, check_similarity=True) -> str:
    """Return validation_content for the monitoring report."""
    method_description = (
        "Each statement is checked against two independent signals, then filtered by four criteria applied in priority order. "
        "<ul>"
        "<li><b>LLM grounding check.</b> The model receives the statements in the batches of the rephrasing step, "
        "each in its final version (paraphrased if it was), with its attributed actor, and the excerpts that "
        "rephrasing had: the statements' own and up to three on each side. "
        "It returns two three-way verdicts per statement: <i>in_text</i> (is its content represented in the "
        "excerpts: what it says the actor holds in its own excerpt, its context in any of them?) "
        "and <i>actor_correct</i> (is the attribution right?) — each “yes”, “uncertain”, or “no”. "
        "The statement is checked as the output gives it, so that what rephrasing added to it is caught here.</li>"
        "<li><b>Filtering.</b> A statement is dropped if: "
        "(1) its rephrased form is empty (rephrasing error); "
        "(2) it is still too close to the source after paraphrasing: shared word pairs above 0.30, or a copied "
        "stretch of 8 words or more, names and figures not counted (see Paraphrasing); "
        "(3) <i>in_text</i> is not “yes” (content not found or uncertain); "
        "(4) <i>actor_correct</i> is “no” (attribution judged wrong; “uncertain” passes).</li>"
        "</ul>"
    )
    if not check_similarity:
        method_description += "<p><em>Paraphrasing was turned off for this run, so criterion (2) was not applied.</em></p>"
    content_parts = []
    for entry in validated_statements:
        if entry.get("valid"):
            badge = '<span style="background:#d4edda;color:#155724;padding:2px 6px;border-radius:3px;font-size:0.85em">✔</span> '
            opc_att = ""
        else:
            reason = html_lib.escape(entry.get("invalid_reason") or "unknown")
            badge = f'<span style="background:#f8d7da;color:#721c24;padding:2px 6px;border-radius:3px;font-size:0.85em">Invalid: {reason}</span><br>'
            opc_att = "style='opacity: 0.3;'"
        final_rephrased = entry["final_text"] or ""
        section = f"<p><code>{entry['id']}</code> {badge}<span {opc_att}><em>{html_lib.escape(entry['actor'])}:</em><br>"
        if entry.get('validation_error'):
            err = html_lib.escape(entry['validation_error'])
            section += f'<em style="color:red">[VALIDATION ERROR: {err}]</em><br>'
        elif final_rephrased.strip():
            section += f"<strong>{html_lib.escape(final_rephrased)}</strong><br>"
        else:
            error = html_lib.escape(entry.get('rephrasing_error', 'empty rephrased statement'))
            section += f'<em style="color:red">[ERROR: {error}]</em><br>'
        section += "</span></p>"
        content_parts.append(section)
    return (
        f"\n<article><h3>Method</h3>{method_description}</article>\n"
        + "".join(content_parts)
        + "\n"
    )
