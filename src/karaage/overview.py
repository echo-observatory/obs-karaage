"""The overview of a run with `--report`: `index.html`, next to each document's page (#111).

It is built from the outputs in the folder, document by document in the input's order, so that
a resumed run's overview covers the documents done by earlier runs too. It follows the pipeline's
conventions for monitoring reports (pipeline README, "Monitoring reports"): a header, the method
with the run's settings, the figures, then every document, error and warning.
"""

import html as html_lib
import urllib.parse
from collections import Counter

from karaage.articulation import CATEGORIES
from karaage.excerpts import EXCERPT_MAX_CHARS
from karaage.output import STEPS, page
from karaage.rephrasing import BATCH_SIZE, EXCERPT_CONTEXT_OFFSET

OVERVIEW_NAME = "index"     # index.html; `karaage run --report` refuses a document whose file name it would take
STATUSES = ("ok", "partial", "failed")


def _e(value) -> str:
    return html_lib.escape(str(value))


def method_html(settings: dict) -> str:
    """What each step does, with the run's settings (README, "How it works")."""
    anchor, articulation, narrator = settings["topic_anchor"], settings["articulation"], settings["narrator_statements"]
    steps = {
        "segmentation": "Splits the text into clause-level segments, with spaCy and benepar, and cuts where a "
                        "speaker's words start and end: at quote marks, around cues such as \"she said\", and "
                        "before reported clauses. No model is called.",
        "attribution": "An LLM assigns the segments to the actors quoted or cited in the text, with their names, "
                       "aliases, descriptions and kind. Segments in the text's own voice go to "
                       "<code>base_author</code>. A text too long for the model's context, or whose answer can't "
                       "be used, is attributed in parts, with the actors merged by name.",
        "excerpts": f"Groups consecutive segments into excerpts of about {EXCERPT_MAX_CHARS:,} characters at most, "
                    "each dominated by one actor where possible. No model is called.",
        "extraction": "An LLM states the main point of the text, from summaries of its parts when it is longer "
                      "than the context, then extracts up to four statements per actor and excerpt, from the "
                      "actor's own words. "
                      + ("The text's own voice was asked about too: narrator statements were on, by default "
                         "(a document's own setting overrides it)." if narrator else
                         "The text's own voice wasn't asked about: narrator statements were off, by default "
                         "(a document's own setting overrides it).")
                      + " The sources the text only describes, such as \"officials\", never are.",
        "rephrasing": f"An LLM rewrites each statement so that it stands alone, in batches of {BATCH_SIZE}, with "
                      f"its excerpts and up to {EXCERPT_CONTEXT_OFFSET} on each side, the text's main point as "
                      "backdrop"
                      + (", and the topic anchor as a nudge toward the context that connects it to the centre of "
                         "the discussion." if anchor else ". No topic anchor was given."),
        "validation": "An LLM checks that each statement, as rephrased, is in the text and attributed to the "
                      "right actor, with the excerpts that rephrasing saw. A statement that fails is kept in the "
                      "output, marked as rejected with the reason. Statements are not paraphrased: claim "
                      "inference distances the claims from the source (since 3.0.0).",
        "articulation": ("With the topic anchor, an LLM says how each valid statement connects to it, next to the "
                         "statement, never in it, and a second call checks the connection: <i>explicit</i>, "
                         "<i>text</i>, <i>general knowledge</i> or <i>unarticulable</i>. No statement is dropped."
                         if anchor and articulation else
                         "Didn't run: " + ("it was turned off." if anchor else "no topic anchor was given.")),
    }
    items = "".join(f"<li><b>{STEPS[name]}.</b> {text}</li>" for name, text in steps.items())
    return (f"<p>Karaage runs these steps on each text, one module each. Each document's page shows every step's "
            f"result, with the step's method in more detail.</p><ol>{items}</ol>"
            "<p>Statements and the report can be close to the source's wording. Statement ids are "
            "<code>&lt;document id&gt;-s&lt;n&gt;</code>, numbered in extraction order.</p>")


def _header_html(settings: dict) -> str:
    p = settings["provenance"]
    build = p.get("model_build") or {}
    build_str = (f", {_e(build.get('format'))} {_e(build.get('quantization'))}" if build.get("format")
                 else f", providers {_e(', '.join(build['providers']))}" if build.get("providers") else "")
    profile_settings = "".join(f"<li><code>{_e(k)}</code>: {_e(v)}</li>" for k, v in p["profile_settings"].items())
    anchor = (f"<p><mark><strong>Topic anchor: </strong>{_e(settings['topic_anchor'])}</mark></p>"
              if settings["topic_anchor"] else "<p>No topic anchor.</p>")
    return (f"<p><small>karaage v{_e(settings['version'])}, commit {_e((settings['commit'] or 'unknown')[:12])} &mdash; "
            f"profile {_e(p['profile'])}: {_e(p['model'])}{build_str} on {_e(p['backend'])} &mdash; "
            f"written {_e(settings['written_at'])}</small></p>"
            f"<details><summary>Profile settings</summary><ul>{profile_settings}</ul></details>{anchor}")


FOLD_ROWS = 20   # a longer table folds under its size (obs-report-style)


def _cell(value, number: bool) -> str:
    """A cell; a (shown, sort key) pair sorts by its key (data-sort), and a number column is right-aligned."""
    shown, key = value if isinstance(value, tuple) else (value, None)
    attrs = (' class="num"' if number else "") + (f' data-sort="{_e(key)}"' if key is not None else "")
    return f"<td{attrs}>{shown}</td>"


def _table(header: list | None, rows: list, numbers: tuple = ()) -> str:
    """A table in its figure. Without a header, a key-value table: each row's first cell is its label.
    With one, a list: sortable from 3 rows, numbers right-aligned (columns `numbers`), folded past FOLD_ROWS."""
    if header is None:
        body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
        return f"<figure><table><tbody>{body}</tbody></table></figure>"
    num = ' class="num"'
    head = "<thead><tr>" + "".join(f"<th{num if i in numbers else ''}>{h}</th>" for i, h in enumerate(header)) + "</tr></thead>"
    body = "".join("<tr>" + "".join(_cell(c, i in numbers) for i, c in enumerate(row)) + "</tr>" for row in rows)
    sortable = ' class="sortable"' if len(rows) >= 3 else ""
    table = f"<figure><table{sortable}>{head}<tbody>{body}</tbody></table></figure>"
    return f"<details open><summary>Table: {len(rows):,} rows</summary>{table}</details>" if len(rows) > FOLD_ROWS else table


def _where(e: dict) -> str:
    return e["step"] + (f", excerpt {e['excerpt']}" if e.get("excerpt") else "") + (
        f", {e['statement']}" if e.get("statement") else "")


def _other_run(data: dict, settings: dict) -> str | None:
    """What differs between the run that made an output and this one, or None."""
    p, current = data.get("provenance") or {}, settings["provenance"]
    differences = []
    if p.get("version") != settings["version"]:
        differences.append(f"version {p.get('version')}")
    if p.get("profile") != current["profile"]:
        differences.append(f"profile {p.get('profile')}")
    if p.get("topic_anchor") != settings["topic_anchor"]:
        differences.append("another topic anchor" if p.get("topic_anchor") else "no topic anchor")
    if p.get("articulation", False) != (bool(settings["topic_anchor"]) and settings["articulation"]):
        differences.append(f"articulation {'on' if p.get('articulation') else 'off'}")
    return ", ".join(differences) or None


def build_overview(entries: list, settings: dict) -> str:
    """The run's overview page.

    entries: one per input document, in order: {"id", "name" (its file name without extension),
    "data" (its output, or None when there is none), "report" (whether its page exists)}.
    settings: this run's {"version", "commit", "provenance" (the backend's, as in outputs),
    "topic_anchor", "articulation", "narrator_statements", "written_at"}.
    """
    outputs = [e["data"] for e in entries if e["data"]]
    statuses = Counter(d["status"] for d in outputs)
    statements = [s for d in outputs for s in d["statements"]]
    kept = [s for s in statements if s["valid"]]
    rejected = Counter(s["rejection_reason"] or "unknown" for s in statements if not s["valid"])
    categories = Counter(s["articulation"]["category"] for s in kept if s["articulation"])
    actors = [a for d in outputs for a in d["actors"]]
    kinds = Counter((a["kind"] or "other") if a["named"] else "described only" for a in actors)
    errors = [(e, d) for d in outputs for e in d["errors"]]
    warnings = [(w, d) for d in outputs for w in d["warnings"]]
    seconds = Counter()
    for d in outputs:
        seconds.update((d.get("provenance") or {}).get("step_seconds") or {})
    chars = sum(d["text_length"] for d in outputs)
    total_seconds = sum(seconds.values())
    missing = [e for e in entries if not e["data"]]
    other = [(e, _other_run(e["data"], settings)) for e in entries if e["data"]]
    other = [(e, why) for e, why in other if why]

    figures = [
        ("Documents", f"{len(entries)}: " + ", ".join(f"{statuses[s]} {s}" for s in STATUSES)
         + (f", {len(missing)} without an output" if missing else "")),
        ("Characters", f"{chars:,}"),
        ("Actors", f"{len(actors)}: " + ", ".join(f"{n} {k}" for k, n in kinds.most_common())),
        ("Statements", f"{len(statements)} extracted, {len(kept)} kept, {len(statements) - len(kept)} rejected"),
        ("Rejected, by reason", ", ".join(f"{n} {_e(r)}" for r, n in rejected.most_common()) or "none"),
        ("Articulation, kept statements", ", ".join(f"{categories[c]} {c.replace('_', ' ')}" for c in CATEGORIES)
         if categories else "didn't run"),
        ("Attributed in parts", f"{sum(1 for d in outputs if d['attribution_splits'])} documents"),
        ("Errors", f"{len(errors)}: " + ", ".join(f"{n} {s}" for s, n in Counter(e['step'] for e, _ in errors).most_common())
         if errors else "none"),
        ("Warnings", f"{len(warnings)}: " + ", ".join(f"{n} {c}" for c, n in Counter(w['code'] for w, _ in warnings).most_common())
         if warnings else "none"),
        ("Time", f"{total_seconds:,.0f} s, {total_seconds / max(chars / 1000, 0.001):.1f} s per 1,000 characters: "
         + ", ".join(f"{STEPS.get(s, s).lower()} {seconds[s]:,.0f} s" for s in STEPS if s in seconds)),
    ]
    figures_html = _table(None, figures)

    def link(e):
        label = f"<code>{_e(e['id'])}</code>"
        # The file name is percent-encoded already (output_name): its % must be encoded again in a URL.
        return f'<a href="{_e(urllib.parse.quote(e["name"]))}.html">{label}</a>' if e["report"] else label

    rows = []
    for e in entries:
        d = e["data"]
        if not d:
            rows.append([link(e), "no output", "", "", "", "", "", "", ""])
            continue
        n_kept = sum(s["valid"] for s in d["statements"])
        cats = Counter(s["articulation"]["category"] for s in d["statements"] if s["valid"] and s["articulation"])
        rows.append([
            (link(e), e["id"]), d["status"], (f"{d['text_length']:,}", d["text_length"]), len(d["actors"]),
            (f"{n_kept} of {len(d['statements'])}", n_kept),
            ", ".join(f"{n} {c.replace('_', ' ')}" for c, n in cats.most_common()),
            len(d["errors"]), len(d["warnings"]),
            f"{sum(((d.get('provenance') or {}).get('step_seconds') or {}).values()):.0f}",
        ])
    documents_html = _table(["Document", "Status", "Characters", "Actors", "Kept", "Articulation", "Errors",
                             "Warnings", "Seconds"], rows, numbers=(2, 3, 4, 6, 7, 8))

    def doc_link(d):
        e = next(x for x in entries if x["data"] is d)
        return link(e)

    errors_html = (_table(["Document", "Where", "Message"],
                          [[doc_link(d), _e(_where(e)), f"<code>{_e(e['message'])}</code>"] for e, d in errors])
                   if errors else "<p>None.</p>")
    warnings_html = (_table(["Document", "Code", "Message"],
                            [[doc_link(d), f"<code>{_e(w['code'])}</code>", _e(w["message"])] for w, d in warnings])
                     if warnings else "<p>None.</p>")
    other_html = ("<p>Made by another run than this one, with:</p>"
                  + _table(["Document", "Differs by"], [[link(e), _e(why)] for e, why in other])
                  if other else "<p>Every output was made with this run's version, profile and settings.</p>")

    sections = [
        ("Method", method_html(settings)),
        ("Figures", figures_html),
        ("Documents", "<p>Each document links to its page. Kept: valid statements, of those extracted.</p>"
                      + documents_html),
        ("Errors", "<p>Errors leave a document partial or failed. Running the same command again retries those "
                   "documents. Each document's page shows its errors, and its output records the model's answer "
                   "for an answer that couldn't be used.</p>" + errors_html),
        ("Warnings", warnings_html),
        ("Runs", other_html),
    ]
    body = "\n".join(f'<h2 id="{t.lower()}">{t}</h2>\n{h}' for t, h in sections)
    main = f"<h1>Karaage run overview</h1>\n{_header_html(settings)}\n{body}"
    return page("Karaage run overview", main, outline=[(t, t.lower(), []) for t, _ in sections])
