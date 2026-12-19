"""`karaage run` on a JSONL file (docs/design-1.1.0.md, sections 5, 6.1 and 6.2)."""

import hashlib
import json

import obs_report_style
import pytest

import karaage
from karaage import cli
from karaage.batch import InputError, is_done, output_name, parse_fields, read_documents, run_documents
from conftest import EXPECTED, INVENTED_TEXT, as_document, check_output, comparable


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def test_output_names():
    assert [output_name(i) for i in ("19", "doc-1_a.b~c", "a/b", "50%", "..", "é")] == [
        "19", "doc-1_a.b~c", "a%2Fb", "50%25", "%2E.", "%C3%A9"]
    ids = ["a/b", "a%2Fb", "a b", "a+b", "a%20b", ".x", "%2Ex", "x.", "é", "%C3%A9"]
    assert len({output_name(i) for i in ids}) == len(ids)


def test_field_mapping(tmp_path):
    path = write_jsonl(tmp_path / "docs.jsonl", [
        {"doc": 7, "body": "A text.", "headline": "A title", "date": "2020-01-02", "other": 1},
        {"doc": "b", "body": "Another text.", "date": None, "opinion": True},
    ])
    fields = parse_fields(["id=doc", "text=body", "title=headline", "published_at=date", "narrator_statements=opinion"])
    assert read_documents(path, fields) == [
        {"id": 7, "text": "A text.", "title": "A title", "published_at": "2020-01-02"},
        {"id": "b", "text": "Another text.", "narrator_statements": True},
    ]
    for spec in ["published_at", "date=published_at", "title="]:
        with pytest.raises(InputError):
            parse_fields([spec])


def test_input_problems_are_listed_before_running(tmp_path):
    path = tmp_path / "docs.jsonl"
    path.write_text("\n".join([
        '{"id": 1, "text": "ok"}',
        '{"id": 2, "text": "no closing brace"',
        '["not", "an", "object"]',
        '{"text": "no id"}',
        '{"id": 3}',
        '{"id": 1, "text": "same id as line 1"}',
        '{"id": "A", "text": "x"}',
        '{"id": "a", "text": "same file name as A on a file system that ignores case"}',
        "",
    ]), encoding="utf-8")
    with pytest.raises(InputError) as raised:
        read_documents(path)
    lines = [line.split(":")[0].strip() for line in str(raised.value).splitlines()[1:]]
    assert lines == ["line 2", "line 3", "line 4", "line 5", "line 6", "line 8"]


def test_topic_anchor_file(tmp_path):
    path = tmp_path / "anchor.jsonl"
    path.write_text(json.dumps({"query": "cheese", "language": "en", "topic_anchor": " About cheese. ",
                                "rationale": "…"}) + "\n")
    assert cli.read_topic_anchor(path) == "About cheese."
    for content in ("", "{}\n", '{"topic_anchor": ""}\n', "[1]\n", "not json\n", '{"topic_anchor": "A"}\n{"topic_anchor": "B"}\n'):
        path.write_text(content)
        with pytest.raises(ValueError):
            cli.read_topic_anchor(path)


def test_a_bad_topic_anchor_file_stops_the_run(tmp_path, capsys):
    (tmp_path / "in.jsonl").write_text(json.dumps({"id": "a", "text": "A text."}) + "\n")
    (tmp_path / "anchor.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--input", str(tmp_path / "in.jsonl"), "--output", str(tmp_path / "out"),
                  "--topic-anchor", str(tmp_path / "anchor.jsonl")])
    assert stop.value.code == 2 and "no topic_anchor text" in capsys.readouterr().err


def test_done_means_ok_on_the_same_text():
    sha = hashlib.sha256("A text.".encode()).hexdigest()
    assert is_done({"status": "ok", "text_sha256": sha}, "A text.")
    assert not is_done({"status": "ok", "text_sha256": sha}, "A changed text.")
    assert not is_done({"status": "partial", "text_sha256": sha}, "A text.")
    assert not is_done(None, "A text.")


@pytest.fixture
def replay(resources, monkeypatch):
    if resources.client.mode != "replay":
        pytest.skip("replays recorded responses")
    monkeypatch.setattr(karaage, "setup", lambda **kwargs: resources)
    # Look up each document's own recording first, named as in test_articles: recordings of
    # one article with other settings share some requests, with other responses.
    run = karaage.run

    def run_own_recording(document, resources, **kw):
        resources.client.use_recording(str(document["id"]))
        return run(document, resources, **kw)
    monkeypatch.setattr(karaage, "run", run_own_recording)
    return resources


def test_run_command(tmp_path, articles, replay, monkeypatch):
    records = [{k: articles[i][k] for k in ("id", "text", "title", "date")} for i in (4, 15)]
    records.append({"id": "invented/1", "text": INVENTED_TEXT})   # no recorded responses: it fails
    out = tmp_path / "out"
    argv = ["run", "--input", str(write_jsonl(tmp_path / "docs.jsonl", records)), "--output", str(out),
            "--report", "--field", "published_at=date"]
    assert cli.main(argv) == 1   # a document failed
    assert sorted(p.name for p in out.iterdir()) == [
        "15.html", "15.json", "4.html", "4.json", "assets", "index.html", "invented%2F1.html", "invented%2F1.json"]
    assert sorted(p.name for p in (out / "assets").iterdir()) == [obs_report_style.CSS_NAME, obs_report_style.JS_NAME]
    for article_id in (4, 15):
        data = json.loads((out / f"{article_id}.json").read_text(encoding="utf-8"))
        check_output(data, articles[article_id]["text"])
        assert comparable(data) == json.loads((EXPECTED / f"{article_id}.json").read_text(encoding="utf-8"))
        page = (out / f"{article_id}.html").read_text(encoding="utf-8")
        assert '<a href="index.html">Run overview</a>' in page
        for s in data["statements"]:   # each statement under its id, as an anchor (#111)
            assert f'<section id="{s["id"]}">' in page
    assert json.loads((out / "invented%2F1.json").read_text(encoding="utf-8"))["status"] == "failed"

    # The run's overview links to every document's page, and lists the failure (#111).
    overview = (out / "index.html").read_text(encoding="utf-8")
    assert f'href="assets/{obs_report_style.CSS_NAME}"' in overview and "//" not in overview.split("</head>")[0]   # offline
    for href in ("4", "15", "invented%252F1"):   # the file invented%2F1.html
        assert f'<a href="{href}.html">' in overview
    assert "3: 2 ok, 0 partial, 1 failed" in overview and "No recorded response" in overview

    # Running again skips the documents that are ok, and retries the one that failed.
    calls, run = [], karaage.run
    monkeypatch.setattr(karaage, "run", lambda document, resources, **kw: calls.append(document["id"]) or run(document, resources, **kw))
    assert cli.main(argv) == 1 and calls == ["invented/1"]


def test_overview_name_is_refused_with_report(tmp_path, capsys):
    path = write_jsonl(tmp_path / "docs.jsonl", [{"id": "Index", "text": "A text."}])
    with pytest.raises(SystemExit):
        cli.main(["run", "--input", str(path), "--output", str(tmp_path / "out"), "--report"])
    assert "index.html" in capsys.readouterr().err


def test_overview_covers_a_resumed_run(tmp_path, articles, replay):
    documents = [as_document(articles[i]) for i in (4, 15)]
    out = tmp_path / "out"
    run_documents(documents[:1], out, replay, report=True)
    run_documents(documents, out, replay, report=True)   # 4 is skipped, 15 is run
    overview = (out / "index.html").read_text(encoding="utf-8")
    assert '<a href="4.html">' in overview and '<a href="15.html">' in overview and "2: 2 ok" in overview


def test_interrupted_run_resumes(tmp_path, articles, replay, monkeypatch):
    documents = [as_document(articles[i]) for i in (4, 15)]
    out = tmp_path / "out"
    calls, run = [], karaage.run

    def interrupted_at_15(document, resources, **kw):
        if document["id"] == 15:
            raise KeyboardInterrupt
        return run(document, resources, **kw)
    monkeypatch.setattr(karaage, "run", interrupted_at_15)
    with pytest.raises(KeyboardInterrupt):
        run_documents(documents, out, replay)
    assert [p.name for p in out.iterdir()] == ["4.json"]

    monkeypatch.setattr(karaage, "run", lambda document, resources, **kw: calls.append(document["id"]) or run(document, resources, **kw))
    statuses = run_documents(documents, out, replay)
    assert calls == [15] and statuses["skipped"] == 1 and sum(statuses.values()) == 2


def test_outputs_made_otherwise_are_skipped_with_a_warning(tmp_path, articles, replay, capsys):
    records = [{k: articles[i][k] for k in ("id", "text", "title", "date")} for i in (4, 15)]
    out = tmp_path / "out"
    argv = ["run", "--input", str(write_jsonl(tmp_path / "docs.jsonl", records)), "--output", str(out),
            "--field", "published_at=date"]
    assert cli.main(argv) == 0
    # With another setting, these outputs are skipped as done, with a warning that they were made otherwise.
    capsys.readouterr()
    assert cli.main(argv + ["--narrator-statements"]) == 0
    assert "2 of them were made by another profile, Karaage version, narrator setting, topic anchor or articulation setting" in capsys.readouterr().out
