"""Steps that must carry on when part of their work fails (no LLM needed)."""

from karaage import extraction, rephrasing, validation
from karaage.validation import apply_validation_filter, run_validation


def test_validation_after_failed_rephrasing_batch():
    # A failed rephrasing batch leaves its statements without a summary;
    # validation used to raise KeyError: 'summary' and fail the whole document.
    statements = [{"id": 0, "actor": "Ann", "statement": "S", "excerpt": "P", "rephrasing_error": "timeout"}]
    validated = apply_validation_filter(run_validation(statements))   # no LLM call is made
    assert [(s["valid"], s["invalid_reason"]) for s in validated] == [(False, "rephrasing error")]


def test_failed_excerpt_is_returned(monkeypatch):
    def failing_call(*args, **kwargs):
        raise RuntimeError("backend down")
    monkeypatch.setattr(extraction.llm, "complete_json", failing_call)
    excerpts = [{"text": "x" * 300, "segments": [0], "actor_pcts": {"Ann": 100.0}, "actor_chars": {"Ann": 300}}]
    statements, errors = extraction.extract_statements(excerpts, "main point")
    assert statements == [] and errors == [{"excerpt_index": 0, "error": "RuntimeError: backend down", "answer": None}]


def test_narrator_text_counts_in_the_share_gate_only_when_asked_about(monkeypatch):
    # Ann has 20% of the excerpt, the rest is the narrator's: with the narrator's statements off,
    # her share is of the actors' text alone, so she is asked about (#57).
    asked = []
    def complete_json(system, prompt, schema, **kwargs):
        asked.append(sorted(schema["properties"]))
        return {actor: [] for actor in schema["properties"]}
    monkeypatch.setattr(extraction.llm, "complete_json", complete_json)
    excerpt = {"text": "x" * 1000, "segments": [0], "actor_pcts": {"base_author": 80.0, "Ann": 20.0},
               "actor_chars": {"base_author": 800, "Ann": 200}}
    extraction.analyze_excerpt([excerpt], 0, "main point", narrator_statements=False)
    extraction.analyze_excerpt([excerpt], 0, "main point", narrator_statements=True)
    assert asked == [["Ann"], ["base_author"]]


def test_sources_only_described_are_asked_about_only_with_the_narrator(monkeypatch):
    # "officials" (kind "unknown") has 60% of the excerpt and Ann 40%: with the narrator's
    # statements off, neither the narrator nor "officials" is asked about, nor counts in Ann's share (#56).
    asked = []
    def complete_json(system, prompt, schema, **kwargs):
        asked.append(sorted(schema["properties"]))
        return {actor: [] for actor in schema["properties"]}
    monkeypatch.setattr(extraction.llm, "complete_json", complete_json)
    excerpt = {"text": "x" * 1000, "segments": [0],
               "actor_pcts": {"officials": 60.0, "Ann": 20.0, "base_author": 20.0},
               "actor_chars": {"officials": 600, "Ann": 200, "base_author": 200}}
    extraction.analyze_excerpt([excerpt], 0, "main point", narrator_statements=False, unknown_actors={"officials"})
    extraction.analyze_excerpt([excerpt], 0, "main point", narrator_statements=True, unknown_actors={"officials"})
    assert asked == [["Ann"], ["officials"]]


def fake_segments_and_excerpts(n_excerpts, chars_per_excerpt):
    segments = [{"id": i, "text": "x" * chars_per_excerpt} for i in range(n_excerpts)]
    excerpts = [{"segments": [i]} for i in range(n_excerpts)]
    return segments, excerpts


def test_parts_fit_the_budget_and_are_balanced():
    segments, excerpts = fake_segments_and_excerpts(10, 400)   # about 100 tokens per excerpt
    parts = extraction.split_into_parts(segments, excerpts, budget=350)
    sizes = [extraction.estimate_tokens(p) for p in parts]
    assert len(parts) == 4 and max(sizes) <= 350 and max(sizes) - min(sizes) <= 110
    assert "\n".join(parts) == extraction.format_segments(segments)


def test_title_and_date_head_the_text():
    assert extraction.with_header("TEXT") == "TEXT"
    assert extraction.with_header("TEXT", title="T", published_at="2020-01-02") == "Title: T\nPublished: 2020-01-02\n\nTEXT"


def test_main_point_of_a_long_text_comes_from_part_summaries(monkeypatch):
    calls = []
    def fake_complete_model(system, user, model_cls, **kwargs):
        calls.append(model_cls.__name__)
        return model_cls(**{next(iter(model_cls.model_fields)): f"answer {len(calls)}"})
    monkeypatch.setattr(extraction.llm, "complete_model", fake_complete_model)
    monkeypatch.setattr(extraction.llm, "context_tokens", lambda: 8000)

    segments, excerpts = fake_segments_and_excerpts(5, 400)
    assert extraction.extract_main_point(segments, excerpts) == ("answer 1", "single", [])

    calls.clear()
    segments, excerpts = fake_segments_and_excerpts(100, 1200)   # about 30,000 tokens
    main_point, method, summaries = extraction.extract_main_point(segments, excerpts)
    assert method == "chunked" and len(summaries) == 5 and calls == ["PartSummary"] * 5 + ["MainPoint"]


def test_paraphrasing_off():
    from karaage import paraphrasing
    from karaage.validation import validate_statement
    close = {"id": 0, "actor": "Ann", "excerpt": "the deal will close by March",
             "rephrased_statement": "The deal will close by March.", "summary": "The deal closes in March."}
    statements, html = paraphrasing.step_6_paraphrase([dict(close)], sim_model=None, enabled=False)
    s = statements[0]   # scored, but nothing paraphrased: the model is never called
    assert s["rouge2_rephrased"] > paraphrasing.ROUGE2_THRESHOLD and s["paraphrased"] is False
    assert "turned off" in html and "1 statement of 1 is above the threshold" in html
    s.update(in_text="yes", actor_correct="yes")
    assert validate_statement(s) == (False, "too similar to source")
    assert validate_statement(s, check_similarity=False) == (True, None)


ANSWER = {"content": '{"a"', "finish_reason": "length", "usage": None, "provider": None}


def failing_on_an_answer(*args, **kwargs):
    error = ValueError("The answer was cut off by the token limit (max_tokens=8000).")
    error.answer = ANSWER
    raise error


def test_a_failed_excerpt_keeps_its_answer(monkeypatch):
    monkeypatch.setattr(extraction.llm, "complete_json", failing_on_an_answer)
    excerpts = [{"text": "x" * 300, "segments": [0], "actor_pcts": {"Ann": 100.0}, "actor_chars": {"Ann": 300}}]
    _, errors = extraction.extract_statements(excerpts, "main point")
    assert errors[0]["answer"] == ANSWER


def test_each_statement_of_a_failed_rephrasing_batch_keeps_the_answer(monkeypatch):
    monkeypatch.setattr(rephrasing.llm, "complete_model", failing_on_an_answer)
    monkeypatch.setattr(rephrasing.llm, "context_tokens", lambda: 8000)
    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0} for n in range(3)]
    monkeypatch.setattr(rephrasing, "make_batch_prompt", lambda batch, excerpts, main_point: "prompt")
    result = rephrasing.rephrase_statements(statements, [], "main point")
    assert [s["rephrasing_answer"] for s in result] == [ANSWER] * 3
    assert all(s["rephrasing_error"].startswith("ValueError: The answer was cut off") for s in result)


def test_a_failed_validation_keeps_its_answer(monkeypatch):
    monkeypatch.setattr(validation.llm, "complete_model", failing_on_an_answer)
    monkeypatch.setattr(validation.llm, "context_tokens", lambda: 8000)
    statements = [{"id": 0, "actor": "Ann", "statement": "S", "excerpt": "P", "final_text_short": "A summary."}]
    assert run_validation(statements)[0]["validation_answer"] == ANSWER


def test_each_step_sends_the_output_limit_of_its_schema(monkeypatch):
    # Sized to the longest answer the schema allows, not to the context (#49).
    from karaage import paraphrasing
    sent = []
    def recording_call(system, user, model_cls, *, max_tokens, **kwargs):
        sent.append(max_tokens)
        raise RuntimeError("stop here")
    for module in (rephrasing, paraphrasing, validation):
        monkeypatch.setattr(module.llm, "complete_model", recording_call)
    monkeypatch.setattr(rephrasing, "make_batch_prompt", lambda batch, excerpts, main_point: "prompt")

    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0} for n in range(7)]
    rephrasing.rephrase_statements(statements, [], "main point")
    assert sent == [4 * 512, 3 * 512]   # batches of 4 and 3 statements

    sent.clear()
    run_validation([{"id": 0, "actor": "Ann", "statement": "S", "excerpt": "P", "final_text_short": "A summary."}])
    assert sent == [200]

    sent.clear()
    try:
        paraphrasing._paraphrase_text("A statement.", 0.9, "An excerpt.", None, paraphrasing.ParaphraseResult)
    except RuntimeError:
        pass
    assert sent == [1000]
