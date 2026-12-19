"""The output of one document and its HTML report (docs/design-1.1.0.md, section 6).

The output's JSON Schema is schemas/output.schema.json.
"""

import datetime
import hashlib
import html as html_lib
import json
import os
import pathlib
import re
import unicodedata
from importlib.resources import files

from karaage.attribution import ACTOR_COLORS, AttributionResult, ranked_actors

TOOL = "karaage"

# The steps, as named in the output, with their titles in the HTML report.
STEPS = {
    "segmentation": "Segmentation",
    "attribution": "Attribution",
    "excerpts": "Excerpts",
    "extraction": "Key statements extraction",
    "rephrasing": "Rephrasing",
    "validation": "Validation",
    "articulation": "Articulation",
}

# A text looks English when enough of its words are frequent English function words.
# They make up 25% to 40% of the words of the test articles, and under 6% of the words
# of invented Danish, French, German and Spanish texts (tests/test_output.py).
ENGLISH_STOPWORDS = frozenset("""
    the of and to a in is that it for was on with as by be this are from his her he she
    have has had not but or an they which were their said will would been its who we you
""".split())
ENGLISH_MIN_SHARE = 0.15
ENGLISH_MIN_WORDS = 20      # shorter texts are not checked


def output_schema() -> dict:
    """The JSON Schema of the output."""
    return json.loads(files("karaage").joinpath("schemas", "output.schema.json").read_text(encoding="utf-8"))


def timestamp(value: datetime.datetime) -> str:
    """UTC in the snapshot format, YYYY-MM-DDTHH:MM:SSZ."""
    return value.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def text_warnings(text: str) -> list[dict]:
    """Warnings about input that looks wrong. Karaage runs anyway, on the text as given."""
    warnings = []
    if unicodedata.normalize("NFC", text) != text:
        warnings.append({"code": "text-not-nfc", "message": "The text is not in Unicode NFC."})
    if "\r" in text:
        warnings.append({"code": "text-has-carriage-return", "message": "The text contains carriage returns (\\r)."})
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(words) >= ENGLISH_MIN_WORDS:
        share = sum(word in ENGLISH_STOPWORDS for word in words) / len(words)
        if share < ENGLISH_MIN_SHARE:
            warnings.append({
                "code": "text-not-english",
                "message": f"The text does not look like English: only {share:.0%} of its words are common English words.",
            })
    return warnings


def flat_name(name: str) -> str:
    """A name as compared with the text: lowercased, spaces collapsed, typographic apostrophes made plain."""
    return " ".join(name.lower().replace("\u2019", "'").replace("\u2018", "'").split())


def actor_warnings(text: str, actors: list) -> list[dict]:
    """Warnings about actors whose canonical name does not occur in the text (#54).

    Case, spacing and the form of apostrophes are ignored. The name is kept as the model gave it:
    the warning only flags it, for a reader or for reconciliation downstream.
    """
    flat_text = flat_name(text)
    return [{"code": "actor-name-not-in-text",
             "message": f"The actor name \"{actor.canonical_name}\" does not occur in the text."}
            for actor in actors if flat_name(actor.canonical_name) not in flat_text]


def snapshot_kind(kind):
    """The snapshot specification's actor kinds: person, organisation, or null for anything else."""
    return kind if kind in ("person", "organisation") else None


def error(step: str, message: str, *, excerpt: int | None = None, statement: str | None = None,
          answer: dict | None = None) -> dict:
    return {"step": step, "excerpt": excerpt, "statement": statement, "message": message, "answer": answer}


def statement_id(document_id: str, s: dict) -> str:
    """<document_id>-s<n>, n counted from 1 in extraction order (s["id"] counts from 0)."""
    return f"{document_id}-{statement_label(s)}"


def statement_label(s: dict) -> str:
    """s<n>, as the report's step sections name a statement: the end of its id in the output."""
    return f"s{s['id'] + 1}"


def build_statement(s: dict, document_id: str, segments_by_id: dict, aliases_by_actor: dict) -> dict:
    """A statement of the output, as rephrased and validated."""
    return {
        "id": statement_id(document_id, s),
        "actor": s["actor"],
        "actor_aliases": aliases_by_actor.get(s["actor"], [s["actor"]]),
        "text": s.get("rephrased_statement") or None,
        # The excerpt's offsets (docs/design-1.1.0.md, section 3.2).
        "char_start": segments_by_id[min(s["segments"])]["start"],
        "char_end": segments_by_id[max(s["segments"])]["end"],
        "valid": s["valid"],
        "rejection_reason": s["invalid_reason"],
        # Step 7 (#105): null when it didn't run, for a rejected statement, or when its call failed.
        "articulation": s.get("articulation"),
        "diagnostics": {
            "in_text": s.get("in_text"),
            "actor_correct": s.get("actor_correct"),
        },
    }


def actor_spans(actor, segments: list) -> list[list[int]]:
    """The text given to an actor, as sorted [start, end] offsets, end excluded (docs/design-1.1.0.md, section 3.4).

    Each of its segment ranges is one span. Ranges are clipped to the text's segments,
    whose ids run from 0, as the report does when it marks them.
    """
    last = len(segments) - 1
    spans = []
    for first_id, last_id in actor.segments:
        first_id, last_id = max(first_id, 0), min(last_id, last)
        if first_id <= last_id:
            spans.append([segments[first_id]["start"], segments[last_id]["end"]])
    return sorted(spans)


def output_splits(splits: list, segments: list) -> list[dict]:
    """The splits that attribution made (`run_attribution`), as the output gives them: by where
    the cut falls in the text, the start of the second part."""
    return sorted(({"reason": s["reason"], "char_offset": segments[s["mid"] + 1]["start"], "error": s["error"]}
                   for s in splits), key=lambda split: split["char_offset"])


def statement_errors(statements: list, document_id: str) -> list[dict]:
    """Statements whose rephrasing batch, validation call or articulation failed."""
    errors = []
    for s in statements:
        if "rephrasing_error" in s:
            errors.append(error("rephrasing", s["rephrasing_error"], statement=statement_id(document_id, s),
                                answer=s.get("rephrasing_answer")))
    for s in statements:
        if s.get("validation_error"):
            errors.append(error("validation", s["validation_error"], statement=statement_id(document_id, s),
                                answer=s.get("validation_answer")))
    for s in statements:
        if s.get("articulation_error"):
            errors.append(error("articulation", s["articulation_error"], statement=statement_id(document_id, s),
                                answer=s.get("articulation_answer")))
    return errors


def build_output(
    document_id: str,
    text: str,
    *,
    failure: dict | None,
    excerpt_errors: list,
    segments: list | None,
    attribution: AttributionResult | None,
    statements: list | None,
    main_point: str | None,
    main_point_method: str | None,
    attribution_splits: list,
    provenance: dict,
) -> dict:
    """The output of one document (docs/design-1.1.0.md, section 6.3).

    failure: the error of a step that failed as a whole, or None. The document
    is then `failed`, and the results of the steps that ran are left out.
    excerpt_errors: the excerpts whose extraction failed ({"excerpt_index", "error"}).
    statements: the statements as validated by step 6.
    attribution_splits: the splits made by attribution (`run_attribution`).
    """
    warnings = text_warnings(text)
    if failure:
        status, errors = "failed", [failure]
        actors, statements_out, main_point, main_point_method, splits_out = [], [], None, None, []
    else:
        errors = [error("extraction", e["error"], excerpt=e["excerpt_index"] + 1, answer=e.get("answer"))
                  for e in excerpt_errors]
        errors += statement_errors(statements, document_id)
        status = "partial" if errors else "ok"
        actor_list = attribution.actors
        warnings += actor_warnings(text, actor_list)
        actors = [
            {"canonical_name": actor.canonical_name, "aliases": list(actor.aliases),
             "descriptions": list(actor.descriptions), "kind": snapshot_kind(actor.kind),
             "named": actor.kind != "unknown", "spans": actor_spans(actor, segments)}
            for actor in actor_list
        ]
        aliases_by_actor = {actor.canonical_name: list(dict.fromkeys([actor.canonical_name, *actor.aliases])) for actor in actor_list}
        aliases_by_actor["base_author"] = ["base_author"]
        segments_by_id = {seg["id"]: seg for seg in segments}
        statements_out = [build_statement(s, document_id, segments_by_id, aliases_by_actor) for s in statements]
        splits_out = output_splits(attribution_splits, segments)
    return {
        "document_id": document_id,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "text_length": len(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "main_point": main_point,
        "main_point_method": main_point_method,
        "attribution_splits": splits_out,
        "actors": actors,
        "statements": statements_out,
        "provenance": provenance,
    }


def build_actor_styles(attribution: AttributionResult) -> str:
    """The colour of each actor's CSS class in the report."""
    style_rules = [
        f"  .{css_class} {{ background-color: {ACTOR_COLORS[rank % len(ACTOR_COLORS)]}; }}"
        for rank, (css_class, _) in enumerate(ranked_actors(attribution))
    ]
    return "\n".join(style_rules)


def _slugify(title: str) -> str:
    return re.sub(r'[^\w]+', '-', title.lower()).strip('-')


def write_file(dest, text: str) -> None:
    """Write a file whole or not at all, so that an interrupted run leaves no truncated output."""
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, dest)


def save_results(dest: pathlib.Path, result: dict) -> None:
    write_file(dest, json.dumps(result, indent=2, ensure_ascii=False))


def _problems_html(data: dict) -> str:
    """The document's errors and warnings, for the top of the report."""
    def item(e):
        where = e["step"] + (f", excerpt {e['excerpt']}" if e["excerpt"] else "") + (f", {e['statement']}" if e["statement"] else "")
        return f"<li>{html_lib.escape(where)}: <code>{html_lib.escape(e['message'])}</code></li>"
    parts = []
    if data["errors"]:
        parts.append("<p><strong>Errors</strong></p>\n<ul>" + "".join(item(e) for e in data["errors"]) + "</ul>")
    if data["warnings"]:
        parts.append("<p><strong>Warnings</strong></p>\n<ul>"
                     + "".join(f"<li>{html_lib.escape(w['message'])}</li>" for w in data["warnings"]) + "</ul>")
    return "\n".join(parts)


def statements_html(data: dict, text: str) -> str:
    """The report's last section: the statements as the output gives them, each under its id, as an anchor."""
    intro = ("<p>The statements as the output gives them, valid or not. In the sections above, a statement is "
             "named <code>s&lt;n&gt;</code>, the end of its id. Each one here has its id as an anchor, so that "
             "another report can link to it, and shows the excerpt it comes from, which its offsets point to.</p>")
    if not data["statements"]:
        return intro + "<p><em>No statements.</em></p>"
    parts = []
    for s in data["statements"]:
        sid = html_lib.escape(s["id"])
        verdict = "valid" if s["valid"] else f"rejected: {html_lib.escape(s['rejection_reason'] or 'unknown')}"
        a = s["articulation"]
        articulation = ""
        if a:
            articulation = f"<br><small>Articulation: <i>{a['category'].replace('_', ' ')}</i>"
            if a.get("connection"):
                articulation += f" — {html_lib.escape(a['connection'])}"
            articulation += "</small>"
        rephrased = html_lib.escape(s["text"]) if s["text"] else "<em>no rephrased statement</em>"
        parts.append(
            f'<section id="{sid}"><p><code>{sid}</code> <small>({verdict}; characters '
            f'{s["char_start"]}–{s["char_end"]})</small><br><em>{html_lib.escape(s["actor"])}:</em> '
            f'{rephrased}{articulation}</p>'
            f'<details><summary>Excerpt</summary><p>{html_lib.escape(text[s["char_start"]:s["char_end"]])}</p>'
            f'</details></section>')
    return intro + "\n".join(parts)


def build_report(data: dict, step_html: dict, *, failure: dict | None, steps_run,
                 attribution: AttributionResult | None, text: str = "") -> str:
    """The report of one document: a section per step (STEPS), from the step's HTML
    (`step_html`, by step name), then the statements as the output gives them. The step
    that failed shows its error, and the steps after it, which are not in `steps_run`,
    show that they were skipped."""
    def section_html(name):
        if failure and failure["step"] == name:
            exc_escaped = html_lib.escape(failure["message"])
            return (
                f'<p style="color:#721c24;background:#f8d7da;padding:8px;border-radius:4px">'
                f'<strong>❌ Step failed:</strong><br><code>{exc_escaped}</code></p>'
            )
        if name not in steps_run:
            # A step that didn't run for its own reason, such as articulation without an anchor, says why.
            return step_html.get(name) or '<p><em>Step skipped — a prior step failed.</em></p>'
        return step_html[name]

    sections = [{"title": title, "html": section_html(name)} for name, title in STEPS.items()]
    sections.append({"title": "Statements", "html": statements_html(data, text)})
    actor_styles = build_actor_styles(attribution) if attribution is not None else ""
    return build_html_report(data, actor_styles, sections)


# Where a page written by `karaage run` links to the run's overview (`with_overview_link`).
OVERVIEW_MARK = "        <!-- run overview -->"


def with_overview_link(page: str, href: str) -> str:
    """A document's page with a link to the run's overview, first in its navigation."""
    return page.replace(OVERVIEW_MARK, f'        <a href="{html_lib.escape(href)}">Run overview</a>', 1)


def _run_line(provenance: dict) -> str:
    """What made the output: version, commit, profile, model and build, and when (pipeline README, "Monitoring reports")."""
    build = provenance.get("model_build") or {}
    build_str = (f", {build.get('format')} {build.get('quantization')}" if build.get("format")
                 else f", providers {', '.join(build['providers'])}" if build.get("providers") else "")
    commit = provenance.get("commit") or "unknown"
    return html_lib.escape(f"karaage v{provenance['version']}, commit {commit[:12]} \u2014 profile {provenance['profile']}: "
                           f"{provenance.get('model')}{build_str} on {provenance.get('backend')} \u2014 "
                           f"{provenance['inferred_at']}")


# Where the shared style's files go, next to the pages that link to them (obs-report-style).
ASSETS = "assets"
H3_WITH_ID = re.compile(r'<h3 id="([^"]+)">(.*?)</h3>', re.S)


def write_assets(report_dir) -> None:
    """Write the shared style's stylesheet and script into report_dir/assets, unless they are there already."""
    import obs_report_style
    folder = pathlib.Path(report_dir) / ASSETS
    if not (folder / obs_report_style.CSS_NAME).is_file() or not (folder / obs_report_style.JS_NAME).is_file():
        obs_report_style.write_assets(folder)


def page(title: str, main: str, *, outline: list, header: str = "", style: str = "") -> str:
    """A report page in the pipeline's shared style (obs-report-style): links to other pages in the
    header, an outline of the h2 (and h3 with an id) in the aside, the content in main. It loads the
    style from assets/ next to the page, which write_assets puts there, so that it opens offline.

    outline: [(title, id, [(title, id), ...]), ...].
    """
    import obs_report_style
    items = []
    for text, anchor, subs in outline:
        sub = ("<ul>" + "".join(f'<li><a href="#{a}">{t}</a></li>' for t, a in subs) + "</ul>") if subs else ""
        items.append(f'<li><a href="#{anchor}">{text}</a>{sub}</li>')
    style_tag = f"<style>\n{style}\n</style>\n" if style.strip() else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
{obs_report_style.head(ASSETS + "/")}
{style_tag}</head>
<body>
<header>
{header}
</header>
<aside><nav><ul>{"".join(items)}</ul></nav></aside>
<main>
{main}
</main>
</body>
</html>
"""


def build_html_report(data: dict, actor_styles: str, sections: list) -> str:
    """The report of one document, in the shared style; it opens offline, with the style's files in assets/.

    data: the document's output. sections: list of {"title": str, "html": str}. A section's h3 with an id
    go under it in the outline.
    """
    provenance = data["provenance"]
    document_id = html_lib.escape(data["document_id"])
    outline = [(s["title"], _slugify(s["title"]),
                [(re.sub(r"<[^>]+>", "", t), a) for a, t in H3_WITH_ID.findall(s["html"])]) for s in sections]
    body = "\n\n".join(f'<h2 id="{_slugify(s["title"])}">{s["title"]}</h2>\n{s["html"]}' for s in sections)
    main = (f"<h1>Monitoring Report</h1>\n"
            f'<p><small>Document {document_id} &mdash; status {data["status"]} &mdash; {_run_line(provenance)}</small></p>\n'
            f"{_problems_html(data)}\n\n{body}")
    style = (".seg0 { background-color: #eeeeee; }\n.seg1 { background-color: #d4e0ef; }\n"
             "mark { font-style: normal; }\n" + actor_styles)
    return page(f"Monitoring Report: document {document_id}", main, outline=outline, header=OVERVIEW_MARK, style=style)
