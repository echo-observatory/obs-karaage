"""Step 7: articulate each valid statement with the corpus's topic anchor (#105).

What the step is for, and why it is built as it is:

- **The link to the topic is often not the actor's.** A statement can be valid and stand on
  its own, and still leave a reader asking what it has to do with the corpus: it bears on the
  topic through something it doesn't say, which the article often says near it. Rephrasing
  can't add it, because it must keep to the actor's words, and the link is often the
  journalist's fact. Claim inference can't recover it, because it never sees the source. So
  the connection is written here, next to the statement, never into it.
- **The rule.** When the statement makes its link to the anchor plain, we follow the actor's
  argument: it is `explicit`. When it doesn't, a connection is assumed to exist, since the
  article was selected for the topic, and is made explicit: from the text when the text states
  it (`text`), otherwise from general knowledge (`general_knowledge`). Only when no concrete
  connection can be found is the statement `unarticulable`. The anchor stays a centre, not a
  border: a statement far from it is kept if it can be articulated with it.
- **Flagged, not dropped.** An unarticulable statement stays valid. Whether and where it is
  dropped is decided later. When unsure, keep: a statement wrongly kept can be filtered
  downstream, one wrongly dropped is lost. So a failed call leaves the statement as it was.
- **Shown in the statement?** is judged from the anchor and the statement alone: with the
  article in view, the model reads the article's link into the statement.
- **Generate, then check,** as rephrasing is followed by validation: a single call asked to
  judge and write at once did much worse. The check is strict about the quality of a
  connection, not about keeping the statement: in doubt between substantive and shallow, it
  answers shallow, and the connection is written once more, with the check's reason.
- **The excerpts** are those rephrasing and validation gave the statement. The main point
  orients the model, but a quote counts only if it is found in the title or the excerpts.
  Telling `text` from `general_knowledge` this way is not reliable yet.
"""

import html as html_lib
from karaage.output import statement_label
import logging
import re
from typing import Literal

from pydantic import BaseModel
from tqdm import tqdm

from karaage import llm

log = logging.getLogger(__name__)

# Output limits: an answer is a verdict and a sentence or two. A model caught in a loop then
# fails within them, not after the whole context (#49).
MAX_TOKENS_SHOWN = 100
MAX_TOKENS_ARTICULATION = 800
MAX_TOKENS_CHECK = 600

CATEGORIES = ("explicit", "text", "general_knowledge", "unarticulable")


class Shown(BaseModel):
    shown_in_statement: Literal["yes", "no"]


class Connection(BaseModel):
    subject: str
    text_quote: str
    connection: str


class Check(BaseModel):
    reason: str
    verdict: Literal["already_shown", "substantive", "shallow", "invalid"]


SYSTEM_PROMPT_SHOWN = """A corpus of news articles was selected for a TOPIC, described as the centre of a discussion. You get the TOPIC and one STATEMENT extracted from an article, read on its own, as "[ACTOR] claims that: [STATEMENT]", without the article.

Answer "yes" if the statement itself, as written, makes plain how it bears on the topic: it names the topic's subject or something obviously part of it, or the actor spells the connection out. Answer "no" if a reader of the statement alone would not see how it bears on the topic, even if the article it comes from may say so. Judge the words of the statement only."""

SYSTEM_PROMPT_ARTICULATION = """A corpus of news articles was selected for a TOPIC, described as the centre of a discussion. Statements are extracted from the articles. Your task is to articulate one STATEMENT with the TOPIC: to say how what it is about connects to the topic, so that a reader sees why it belongs to the discussion. An earlier check found that the statement alone doesn't show it. You also get the article's TITLE and the EXCERPTS around the statement. You also get the article's MAIN POINT, a summary written by a model: use it to see what the article is about, but quote only from the TITLE or the EXCERPTS.

Answer in this order:
1. subject: in a few words, what the statement is about.
2. text_quote: copy from the EXCERPTS or the TITLE, character for character, the shortest sentence or part of a sentence that states how the statement's subject connects to the topic. It must state that connection, not just repeat the statement. An empty string if the excerpts don't state it.
3. connection: one or two short sentences that make the connection explicit. Assume that a connection exists: the article was selected for the topic. Say concretely what in the statement's subject meets what in the topic: a cause, an effect, a place, a party, a use, a cost. Build it from text_quote when there is one, otherwise from general knowledge. Write it as a fact about the subject, never as what the actor thinks or why the actor said it. A plausible connection is enough: a later step can drop a statement, but cannot recover one dropped here.
   - Never write a mere category ("this falls under", "this is relevant to", "this is part of the discussion about"): that is no connection.
   - Stop at the concrete link: don't end by restating the TOPIC's words or its description of the subject.
   - The TOPIC may say how some other subjects come into it ("insofar as", "as"): those are examples of connections, not the only ones.
   - An empty string only if you can find no concrete connection at all, from the text or from general knowledge: the statement is in the article for reasons that have nothing to do with the topic.

Examples, with the TOPIC "The discussion is about digital security: attackers and defenders, the computer systems and networks they target and protect, and the data kept on them."
- STATEMENT: "The municipality should hire its own IT staff instead of relying on an outside firm." EXCERPTS include: "After the data leak in the spring, the council asked who is responsible for updating its servers." → text_quote "After the data leak in the spring, the council asked who is responsible for updating its servers"; connection "Whoever maintains the municipality's servers is responsible for updating them, which the council questioned after a data leak."
- STATEMENT: "Working from home has made employees more satisfied." EXCERPTS say nothing about security. → text_quote ""; connection "Working from home moves company data onto home networks and personal devices, which are harder to secure."
- STATEMENT: "The new bakery on the high street opens on Saturday." (from an article on a town where a cyberattack hit the town hall) → text_quote ""; connection "" (no concrete connection: the bakery is in the article for other reasons).
- Wrong: connection "The bakery's opening is relevant to digital security as part of local life." This is a category, not a connection.
- Wrong: connection "Home working matters because it involves attackers and defenders, computer systems and networks, and data." This restates the TOPIC instead of naming the link."""

SYSTEM_PROMPT_CHECK = """You check a CONNECTION that was written to explain how a STATEMENT from a news article belongs to a discussion about a TOPIC. You also get the article's TITLE and the EXCERPTS around the statement.

First give your reason in one or two sentences, then the verdict:
- "already_shown": the statement itself already names the topic's subject or makes its link to the topic plain, so no connection is needed.
- "substantive": the connection ties what this statement is about to the topic's subject through something concrete and specific to it (a cause, an effect, a use, a cost, a party, a place), and every specific fact it asserts is stated in the excerpts or is common knowledge.
- "shallow": the connection is generic (it would fit almost any statement on a similar subject, such as "construction can disrupt habitats" or "this affects land use"); or speculative ("can", "may", "could" with no support in the excerpts); or a category in disguise ("plays a key role in", "is relevant to", "is part of"); or it reaches the topic only by repeating the TOPIC's own words; or it explains the statement without reaching the topic's subject; or it asserts specific facts that the excerpts don't state (such as a place being a habitat, or a link between named things).
- "invalid": the connection goes only through a shared word or name (a street, a place, a product, a plant), only through the fact that the article mentions the topic elsewhere, through a metaphor, through a factual error, or it says that there is no connection.
In doubt between "substantive" and "shallow", answer "shallow": a better connection will then be sought."""


def norm(text: str | None) -> str:
    """Text as quotes are matched: typographic quotes made plain, spaces collapsed, lowercased."""
    text = (text or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().strip('"').lower()


def window(s: dict, excerpts: list) -> str:
    """The excerpts that rephrasing and validation gave the statement, its own marked."""
    first, last = s["context_span"]
    return "\n\n".join(
        f"[EXCERPT {i + 1}{' (the statement comes from this one)' if i == s['excerpt_index'] else ''}]\n"
        f"{excerpts[i]['text'].strip()}"
        for i in range(first, last + 1))


def articulate_statement(s: dict, excerpts: list, title: str | None, main_point: str,
                         topic_anchor: str) -> dict:
    """The articulation of one valid statement: {category, connection, quote, attempts}.

    Each attempt is {connection, quote, verdict, reason}; an attempt that found no connection
    has no verdict. Raises when a call fails: the caller keeps the statement as it was.
    """
    statement = s["rephrased_statement"]
    shown = llm.complete_model(SYSTEM_PROMPT_SHOWN,
                               f"TOPIC: {topic_anchor}\n\nACTOR: {s['actor']}\n\nSTATEMENT: {statement}",
                               Shown, max_tokens=MAX_TOKENS_SHOWN)
    if shown.shown_in_statement == "yes":
        return {"category": "explicit", "connection": None, "quote": None, "attempts": []}

    first, last = s["context_span"]
    source = norm(" ".join([title or ""] + [excerpts[i]["text"] for i in range(first, last + 1)]))
    excerpts_text = window(s, excerpts)
    user = (f"TOPIC: {topic_anchor}\n\nTITLE: {title or ''}\n\nMAIN POINT: {main_point or ''}\n\n"
            f"EXCERPTS:\n{excerpts_text}\n\nACTOR: {s['actor']}\n\nSTATEMENT: {statement}")
    answer = llm.complete_model(SYSTEM_PROMPT_ARTICULATION, user, Connection, max_tokens=MAX_TOKENS_ARTICULATION)
    attempts = []
    for attempt in (1, 2):
        connection, quote = answer.connection.strip(), answer.text_quote.strip()
        if not connection:
            attempts.append({"connection": "", "quote": quote, "verdict": None, "reason": None})
            break
        check = llm.complete_model(
            SYSTEM_PROMPT_CHECK,
            f"TOPIC: {topic_anchor}\n\nTITLE: {title or ''}\n\nEXCERPTS:\n{excerpts_text}\n\n"
            f"STATEMENT: {statement}\n\nCONNECTION: {connection}",
            Check, max_tokens=MAX_TOKENS_CHECK)
        attempts.append({"connection": connection, "quote": quote, "verdict": check.verdict, "reason": check.reason})
        if check.verdict == "already_shown":
            return {"category": "explicit", "connection": None, "quote": None, "attempts": attempts}
        if check.verdict == "substantive":
            found = bool(quote) and norm(quote) in source
            return {"category": "text" if found else "general_knowledge", "connection": connection,
                    "quote": quote if found else None, "attempts": attempts}
        if attempt == 2:
            break
        answer = llm.complete_model(
            SYSTEM_PROMPT_ARTICULATION,
            f"{user}\n\nA first CONNECTION was rejected as {check.verdict}: {connection}\nReason: {check.reason}\n"
            "Look again, in the EXCERPTS first, for a concrete connection specific to this statement. "
            "If there is none, leave connection empty.",
            Connection, max_tokens=MAX_TOKENS_ARTICULATION)
    return {"category": "unarticulable", "connection": None, "quote": None, "attempts": attempts}


def articulate(statements: list, excerpts: list, title: str | None, main_point: str, topic_anchor: str) -> list:
    """Articulate each valid statement; a failed call leaves its statement with no articulation,
    and records the error."""
    valid = [s for s in statements if s.get("valid")]
    for s in statements:
        s["articulation"] = None
    for s in tqdm(valid, desc="Articulation"):
        try:
            s["articulation"] = articulate_statement(s, excerpts, title, main_point, topic_anchor)
        except Exception as e:
            s["articulation_error"] = f"{type(e).__name__}: {e}"
            s["articulation_answer"] = llm.answer_of(e)
            print(f"  ⚠️  Articulation failed for statement {s['id']}: {e}")
    counts = {c: sum(1 for s in valid if (s["articulation"] or {}).get("category") == c) for c in CATEGORIES}
    print("-> Articulation: " + ", ".join(f"{n} {c.replace('_', ' ')}" for c, n in counts.items())
          + (f", {len(valid) - sum(counts.values())} failed" if len(valid) > sum(counts.values()) else ""))
    return statements


def step_7_articulate(statements, excerpts, title, main_point, topic_anchor: str):
    """Articulate the valid statements with the topic anchor."""
    statements = articulate(statements, excerpts, title, main_point, topic_anchor)
    return statements, articulation_monitoring_html(statements, topic_anchor)


def not_run_html(topic_anchor: str | None) -> str:
    """The step's section of the report when it didn't run."""
    reason = "no topic anchor was given" if not topic_anchor else "it was turned off"
    return f"<p><em>Articulation didn't run: {reason}.</em></p>"


def articulation_monitoring_html(statements: list, topic_anchor: str) -> str:
    """The step's section of the report: the method, then each valid statement's articulation."""
    method = (
        "Each valid statement is articulated with the corpus's topic anchor: how what it is about connects to "
        "the centre of the discussion. The result goes next to the statement, never into it, and no statement "
        "is dropped. "
        "<ul>"
        "<li><b>Shown in the statement?</b> From the anchor and the statement alone: if the statement makes "
        "its link plain, it is <i>explicit</i>, and nothing else runs.</li>"
        "<li><b>Articulation.</b> With the title, the main point and the excerpts that rephrasing used, the "
        "model quotes the words of the title or excerpts that state the connection, if any, and writes the "
        "connection as a fact about the subject, never as the actor's view.</li>"
        "<li><b>Check.</b> A second call judges the connection: already shown, substantive, shallow or "
        "invalid; shallow when in doubt. A shallow or invalid connection is written once more, with the "
        "check's reason, and checked again.</li>"
        "<li><b>Category.</b> <i>text</i> when the connection is substantive and its quote is found in the "
        "title or the excerpts, <i>general knowledge</i> when it is substantive without one, "
        "<i>unarticulable</i> when no substantive connection was found. An unarticulable statement stays "
        "valid.</li>"
        "</ul>"
    )
    colours = {"explicit": "#d4edda", "text": "#d1ecf1", "general_knowledge": "#fff3cd", "unarticulable": "#f8d7da"}
    parts = []
    for s in statements:
        if not s.get("valid"):
            continue
        a = s.get("articulation")
        if a is None:
            error = html_lib.escape(s.get("articulation_error", "no articulation"))
            parts.append(f"<p><code>{statement_label(s)}</code> <em style=\"color:red\">[ERROR: {error}]</em></p>")
            continue
        badge = (f'<span style="background:{colours[a["category"]]};padding:2px 6px;border-radius:3px;'
                 f'font-size:0.85em">{a["category"].replace("_", " ")}</span>')
        part = (f"<p><code>{statement_label(s)}</code> {badge} <em>{html_lib.escape(s['actor'])}:</em> "
                f"{html_lib.escape(s['rephrased_statement'])}<br>")
        if a["connection"]:
            part += f"<strong>Connection:</strong> {html_lib.escape(a['connection'])}<br>"
        if a["quote"]:
            part += f"<small>Quote found in the source: “{html_lib.escape(a['quote'])}”</small><br>"
        for n, attempt in enumerate(a["attempts"], 1):
            verdict = attempt["verdict"] or "no connection found"
            part += (f"<small>Attempt {n}: <i>{html_lib.escape(verdict)}</i>"
                     + (f" — {html_lib.escape(attempt['connection'])}" if attempt["connection"] else "")
                     + (f" <br>Reason: {html_lib.escape(attempt['reason'])}" if attempt["reason"] else "")
                     + "</small><br>")
        parts.append(part + "</p>")
    return (f"\n<article><h3>Method</h3>{method}</article>\n"
            f"<p><mark><strong>Topic anchor: </strong>{html_lib.escape(topic_anchor)}</mark></p>\n"
            + "".join(parts) + "\n")
