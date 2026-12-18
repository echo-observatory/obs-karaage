"""Karaage on the recorded test articles, replaying recorded LLM responses (docs/design-1.1.0.md, section 7.1).

Each article's LLM responses are recorded in tests/recordings/<profile>/<id>.json,
and its output must match tests/recordings/<profile>/expected/<id>.json. To
re-record after changing prompts, schemas or the profile, with the profile's
model loaded in LM Studio:

    KARAAGE_LLM_MODE=record uv run pytest tests/test_articles.py

Recording an article rewrites its file from scratch. One article alone:
    KARAAGE_LLM_MODE=record uv run pytest "tests/test_articles.py::test_article[26]"

Three short articles are also run without paraphrasing, recorded as
<id>-no-paraphrase.json, two with the narrator's statements, recorded as
<id>-narrator.json, and two with a topic anchor, recorded as <id>-anchor.json;
they are recorded with the others.

After a change to the output alone, which changes no LLM request, rewrite the
expected outputs from a replay instead:

    KARAAGE_UPDATE_EXPECTED=1 uv run pytest tests/test_articles.py
"""

import html
import json
import logging
import os
import re
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletion

import karaage
from karaage import extraction
from conftest import EXPECTED, INVENTED_TEXT, RECORDED_IDS, as_document, check_output, comparable


@pytest.mark.parametrize("article_id", RECORDED_IDS)
def test_article(article_id, articles, run_article, resources):
    result = run_article(article_id)
    data, text = result.data, articles[article_id]["text"]
    check_output(data, text)
    excerpts = {p["text"] for p in result.excerpts}
    assert all(text[s["char_start"]:s["char_end"]] in excerpts for s in data["statements"])
    assert "<link" not in result.html_report   # self-contained
    assert {a["canonical_name"]: joined(a["spans"]) for a in data["actors"] if a["spans"]} == \
        report_attribution(result.html_report, text)
    assert data["provenance"]["narrator_statements"] is False   # the default (#57)
    assert "base_author" not in {s["actor"] for s in data["statements"]}
    compare_with_expected(str(article_id), data, resources)


def joined(spans: list) -> list:
    """Spans with those that touch joined."""
    out = []
    for start, end in sorted(spans):
        if out and out[-1][1] == start:
            out[-1][1] = end
        else:
            out.append([start, end])
    return out


def report_attribution(report: str, text: str) -> dict:
    """The spans that the report's attribution section marks, by actor name."""
    section = report.split('<a name="attribution"></a>')[1].split("<a name=")[0]
    marked_text = re.findall(r"<p>(.*?)</p>", section, re.DOTALL)[-1]
    spans, offset = {}, 0
    for name, marked, unmarked in re.findall(r'<mark class="actor\d+" title="([^"]*)">(.*?)</mark>|<span>(.*?)</span>',
                                             marked_text, re.DOTALL):
        segment = html.unescape(marked or unmarked)
        assert text[offset:offset + len(segment)] == segment
        if marked:
            spans.setdefault(html.unescape(name), []).append([offset, offset + len(segment)])
        offset += len(segment)
    assert offset == len(text)
    return {name: joined(s) for name, s in spans.items()}


# Short articles where paraphrasing changed statements, run without it too (#28).
WITHOUT_PARAPHRASING = [3, 5, 28]


@pytest.mark.parametrize("article_id", WITHOUT_PARAPHRASING)
def test_article_without_paraphrasing(article_id, articles, resources):
    """Recorded as `<id>-no-paraphrase`; one alone: "tests/test_articles.py::test_article_without_paraphrasing[28]"."""
    name = f"{article_id}-no-paraphrase"
    resources.client.use_recording(name)
    result = karaage.run(as_document(articles[article_id]), resources, paraphrase=False)
    data = result.data
    check_output(data, articles[article_id]["text"])
    assert data["provenance"]["paraphrase"] is False
    assert not any(s["diagnostics"]["paraphrased"] for s in data["statements"])
    assert "too similar to source" not in {s["rejection_reason"] for s in data["statements"]}
    assert "Paraphrasing was turned off" in result.html_report
    compare_with_expected(name, data, resources)


# Short articles also run with the narrator's statements (#57).
WITH_NARRATOR_STATEMENTS = [15, 26]


@pytest.mark.parametrize("article_id", WITH_NARRATOR_STATEMENTS)
def test_article_with_narrator_statements(article_id, articles, resources):
    """Recorded as `<id>-narrator`; one alone: "tests/test_articles.py::test_article_with_narrator_statements[15]".
    The document's own setting overrides the run's."""
    name = f"{article_id}-narrator"
    resources.client.use_recording(name)
    document = {**as_document(articles[article_id]), "narrator_statements": True}
    result = karaage.run(document, resources, narrator_statements=False)
    data = result.data
    check_output(data, articles[article_id]["text"])
    assert data["provenance"]["narrator_statements"] is True
    assert "base_author" in {s["actor"] for s in data["statements"]}
    compare_with_expected(name, data, resources)


# Short articles also run with a topic anchor, which rephrasing takes as a nudge (#88) and
# articulation connects each valid statement to (#105). The anchor is in tests/topic-anchor.jsonl.
WITH_ANCHOR = [22, 26]
ANCHOR = json.loads((Path(__file__).parent / "topic-anchor.jsonl").read_text(encoding="utf-8"))["topic_anchor"]


@pytest.mark.parametrize("article_id", WITH_ANCHOR)
def test_article_with_a_topic_anchor(article_id, articles, resources):
    """Recorded as `<id>-anchor`; one alone: "tests/test_articles.py::test_article_with_a_topic_anchor[26]"."""
    name = f"{article_id}-anchor"
    resources.client.use_recording(name)
    result = karaage.run(as_document(articles[article_id]), resources, topic_anchor=ANCHOR)
    data = result.data
    check_output(data, articles[article_id]["text"])
    assert data["provenance"]["topic_anchor"] == ANCHOR and data["provenance"]["articulation"] is True
    assert "articulation" in data["provenance"]["step_seconds"]
    for s in data["statements"]:
        assert (s["articulation"] is not None) == s["valid"], s["id"]
    assert ANCHOR in result.html_report.split('<a name="articulation"></a>')[1]
    compare_with_expected(name, data, resources)


def test_articulation_can_be_turned_off(articles, resources):
    # Rephrasing still gets the anchor: its answers are replayed from the article's -anchor recording.
    resources.client.use_recording("26-anchor")
    result = karaage.run(as_document(articles[26]), resources, topic_anchor=ANCHOR, articulation=False)
    data = result.data
    check_output(data, articles[26]["text"])
    assert data["provenance"]["articulation"] is False and "articulation" not in data["provenance"]["step_seconds"]
    assert all(s["articulation"] is None for s in data["statements"])
    assert "Articulation didn't run: it was turned off." in result.html_report


def test_without_an_anchor_articulation_doesnt_run(articles, run_article):
    data = run_article(26).data
    assert data["provenance"]["articulation"] is False
    assert all(s["articulation"] is None for s in data["statements"])
    assert "Articulation didn't run: no topic anchor was given." in run_article(26).html_report


def compare_with_expected(name: str, data: dict, resources) -> None:
    """Compare an output with expected/<name>.json, or write it there when recording."""
    expected = EXPECTED / f"{name}.json"
    if resources.client.mode == "record" or os.environ.get("KARAAGE_UPDATE_EXPECTED"):
        expected.parent.mkdir(parents=True, exist_ok=True)
        expected.write_text(json.dumps(comparable(data), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        assert comparable(data) == json.loads(expected.read_text(encoding="utf-8"))


def test_debug_logs(articles, resources, caplog):
    """With the logs on, each call logs its prompt and answer, and the steps their internals;
    the output doesn't change. Article 15 is the shortest."""
    if resources.client.mode != "replay":
        pytest.skip("replays article 15; recording it again here would overwrite test_article[15]'s recording")
    caplog.set_level(logging.DEBUG, logger="karaage")
    resources.client.use_recording("15")
    data = karaage.run(as_document(articles[15]), resources).data
    compare_with_expected("15", data, resources)
    calls = [r.getMessage() for r in caplog.records if r.name == "karaage.llm"]
    attribution_call = next(m for m in calls if m.startswith("AttributionResult: "))
    assert "finish_reason stop" in attribution_call
    prompt, answer = attribution_call.split("\n--- user prompt ---\n")[1].split("\n--- answer ---\n")
    assert "[0] " + articles[15]["text"][:20] in prompt   # the text, as numbered segments
    assert json.loads(answer)["sources"]
    assert {"MainPoint: ", "ExcerptAnalysis: ", "StatementValidationBatch: "} <= {m.split(":")[0] + ": " for m in calls}
    logged = {r.name for r in caplog.records}
    assert {"karaage.segmentation", "karaage.attribution", "karaage.excerpts", "karaage.extraction"} <= logged
    assert any(r.getMessage().startswith("Ranges after range resolution:") for r in caplog.records)


def test_failed_step_gives_a_failed_output(resources, monkeypatch, tmp_path):
    def failing_attribution(*args, **kwargs):
        raise RuntimeError("backend down")
    monkeypatch.setattr("karaage.attribution.step_2_attribute_actors", failing_attribution)

    result = karaage.run({"id": 1001, "text": INVENTED_TEXT}, resources)
    data = result.data
    check_output(data, INVENTED_TEXT)
    assert data["document_id"] == "1001" and data["status"] == "failed"
    assert data["errors"] == [{"step": "attribution", "excerpt": None, "statement": None,
                               "message": "RuntimeError: backend down", "answer": None}]
    assert list(data["provenance"]["step_seconds"]) == ["segmentation", "attribution"]
    assert "RuntimeError: backend down" in result.html_report

    karaage.save(result, data_path=tmp_path / "1001.json", html_path=tmp_path / "1001.html")
    assert json.loads((tmp_path / "1001.json").read_text(encoding="utf-8")) == data


def test_an_answer_cut_off_reaches_the_output(resources, monkeypatch):
    content = '{"sources": [{"name": "Invented answer'
    def cut_off(*args, **kwargs):
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m", "provider": "InventedCloud",
            "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3526, "total_tokens": 3536},
        })
    monkeypatch.setattr(resources.client, "request", cut_off)

    result = karaage.run({"id": 1002, "text": INVENTED_TEXT}, resources)
    data = result.data
    check_output(data, INVENTED_TEXT)
    assert data["status"] == "failed"
    error = data["errors"][0]
    assert error["step"] == "attribution" and error["message"].startswith("ValueError: The answer was cut off by the token limit")
    assert error["answer"] == {"content": content, "finish_reason": "length", "provider": "InventedCloud",
                               "usage": {"prompt_tokens": 10, "completion_tokens": 3526, "total_tokens": 3536}}
    assert "Invented answer" not in result.html_report   # the report lists the error, not the answer


def test_failed_excerpt_gives_a_partial_output(articles, resources, monkeypatch):
    if resources.client.mode != "replay":
        pytest.skip("replays article 26, whose later requests change")
    analyze_excerpt = extraction.analyze_excerpt
    def failing_first_excerpt(excerpts, excerpt_index, *args, **kwargs):
        if excerpt_index == 0:
            raise RuntimeError("backend down")
        return analyze_excerpt(excerpts, excerpt_index, *args, **kwargs)
    monkeypatch.setattr(extraction, "analyze_excerpt", failing_first_excerpt)

    resources.client.use_recording("26")
    data = karaage.run(as_document(articles[26]), resources).data
    check_output(data, articles[26]["text"])
    assert data["status"] == "partial"
    assert data["errors"][0] == {"step": "extraction", "excerpt": 1, "statement": None,
                                 "message": "RuntimeError: backend down", "answer": None}


def test_document_needs_an_id_and_a_text(resources):
    for document in ["text alone", {"text": "no id"}, {"id": "", "text": "empty id"}, {"id": True, "text": "x"},
                     {"id": 1}, {"id": 1, "text": "x", "title": 3}, {"id": 1, "text": "x", "published_at": 2004},
                     {"id": 1, "text": "x", "narrator_statements": "yes"}]:
        with pytest.raises((TypeError, ValueError)):
            karaage.run(document, resources)
