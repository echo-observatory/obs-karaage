"""Steps that must carry on when part of their work fails (no LLM needed)."""

from karaage import extraction, rephrasing, validation
from karaage.validation import apply_validation_filter, run_validation


def test_validation_after_failed_rephrasing_batch():
    # A failed rephrasing batch leaves its statements without a rephrased text;
    # validation used to raise KeyError: 'summary' and fail the whole document.
    statements = [{"id": 0, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0,
                   "batch": 0, "context_span": [0, 0], "rephrasing_error": "timeout"}]
    validated = apply_validation_filter(run_validation(statements, []))   # no LLM call is made
    assert [(s["valid"], s["invalid_reason"]) for s in validated] == [(False, "rephrasing error")]


def test_failed_excerpt_is_returned(monkeypatch):
    def failing_call(*args, **kwargs):
        raise RuntimeError("backend down")
    monkeypatch.setattr(extraction.llm, "complete_json", failing_call)
    excerpts = [{"text": "x" * 300, "segments": [0], "runs": [["Ann", "x" * 300]],
                 "actor_pcts": {"Ann": 100.0}, "actor_chars": {"Ann": 300}}]
    statements, errors = extraction.extract_statements(excerpts, "main point")
    assert statements == [] and errors == [{"excerpt_index": 0, "error": "RuntimeError: backend down", "answer": None}]


def test_every_actor_is_asked_about_however_little_text_they_have(monkeypatch):
    # Ann has 5% of the excerpt, under 100 characters: she is asked about all the same (#66).
    # With the narrator's statements off, neither the narrator nor "officials" (kind "unknown")
    # is asked about (#56, #57).
    asked, prompts = [], []
    def complete_json(system, prompt, schema, **kwargs):
        asked.append(sorted(schema["properties"]))
        prompts.append(prompt)
        return {actor: [] for actor in schema["properties"]}
    monkeypatch.setattr(extraction.llm, "complete_json", complete_json)
    excerpt = {"text": "x" * 1000, "segments": [0],
               "runs": [["officials", "o" * 600], ["base_author", "b" * 350], ["Ann", "a" * 50]],
               "actor_pcts": {"officials": 60.0, "base_author": 35.0, "Ann": 5.0},
               "actor_chars": {"officials": 600, "base_author": 350, "Ann": 50}}
    extraction.analyze_excerpt([excerpt], 0, "main point", narrator_statements=False, unknown_actors={"officials"})
    extraction.analyze_excerpt([excerpt], 0, "main point", narrator_statements=True, unknown_actors={"officials"})
    assert asked == [["Ann"], ["Ann", "base_author", "officials"]]
    # Each actor's words are marked in the focused excerpt (#75).
    assert ('<words of="officials">' + "o" * 600 + '</words><words of="base_author">' + "b" * 350
            + '</words><words of="Ann">' + "a" * 50 + "</words>") in prompts[0]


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


def test_paraphrasing_off(nlp):
    from karaage import paraphrasing
    from karaage.validation import validate_statement
    close = {"id": 0, "actor": "Ann", "excerpt": "the deal will close by March",
             "rephrased_statement": "The deal will close by March."}
    statements, html = paraphrasing.step_6_paraphrase([dict(close)], sim_model=None, nlp=nlp, enabled=False)
    s = statements[0]   # scored, but nothing paraphrased: the model is never called
    assert paraphrasing.too_close(s["rephrased_overlap"]) and s["paraphrased"] is False
    assert "turned off" in html and "1 is still too close; with paraphrasing off, it is kept." in html
    s.update(in_text="yes", actor_correct="yes")
    assert validate_statement(s) == (False, "too similar to source")
    assert validate_statement(s, check_similarity=False) == (True, None)


def test_names_and_figures_dont_count_in_the_overlap(nlp):
    """Only the source's phrasing counts in the ROUGE-2 precision that decides paraphrasing (#91)."""
    from karaage.paraphrasing import PhrasingOverlap, rouge2_precision
    overlap = PhrasingOverlap(nlp)
    excerpt = "Jane Doe met the board of Acme Corp in Paris on 3 March 2026 to discuss the merger."
    same_facts = "In Paris, Acme Corp and Jane Doe held a meeting on 3 March 2026 about combining the firms."
    same_phrasing = "The board will discuss the merger, the firm said."
    assert rouge2_precision(same_facts, excerpt) > 0.3 and overlap(same_facts, excerpt) == 0.0
    assert overlap(same_phrasing, excerpt) > 0.3


def test_a_copied_stretch_is_too_close(nlp):
    """A statement that copies 8 ordinary words in a row is too close, whatever its word pairs (#91)."""
    from karaage.paraphrasing import PhrasingOverlap, too_close, MAX_COPIED_WORDS
    overlap = PhrasingOverlap(nlp)
    excerpt = ("Speaking on Tuesday, Jane Doe said that the new rules would make it far harder for small "
               "farms in the valley to survive the coming winter, and asked the council to reconsider.")
    quote = ("Jane Doe, the head of the farmers' union, warned on Tuesday that the new rules would make it "
             "far harder for small farms to keep going, citing rising costs, falling prices, staff shortages, "
             "late payments and the poor state of rural roads.")
    m = overlap.measure(quote, excerpt)
    assert m["rouge2"] <= 0.3 and m["copied_run"] >= MAX_COPIED_WORDS and too_close(m)
    assert m["copied_stretch"].startswith("that the new rules")
    reworded = "Rules adopted recently threaten the survival of smallholdings, according to the union head."
    assert not too_close(overlap.measure(reworded, excerpt))


class FakeEmbeddings:
    """Embeddings for which every pair of texts has a cosine of 1."""
    def encode(self, text, convert_to_tensor=True):
        import torch
        return torch.ones(4)


def test_a_paraphrase_must_keep_the_meaning(nlp, monkeypatch):
    """An attempt that changes the meaning is retried with the difference as feedback (#93)."""
    from karaage import paraphrasing
    excerpt = "The plan could pay for itself in a decade thanks to the savings on imported oil, the expert said."
    rephrased = "The plan could pay for itself in a decade thanks to the savings on imported oil."
    attempts = iter(["Cheaper oil imports will repay the scheme within ten years.",
                     "Within ten years, lower spending on foreign fuel might cover what the scheme costs."])
    verdicts = iter([("It presents a possibility as a fact.", "no"), ("none", "yes")])
    prompts = []

    def complete_model(system, user, model_cls, **kwargs):
        prompts.append(user)
        if model_cls is paraphrasing.MeaningCheck:
            difference, same = next(verdicts)
            return model_cls(difference=difference, same_meaning=same)
        return model_cls(rephrased_statement=next(attempts))

    monkeypatch.setattr(paraphrasing.llm, "complete_model", complete_model)
    overlap = paraphrasing.PhrasingOverlap(nlp)
    statement = {"id": 0, "excerpt": excerpt, "rephrased_statement": rephrased,
                 "rephrased_overlap": overlap.measure(rephrased, excerpt)}
    paraphrasing.paraphrase_statements([statement], FakeEmbeddings(), overlap)
    assert statement["paraphrased_statement"].startswith("Within ten years")
    assert statement["paraphrased_meaning"]["same_meaning"] == "yes"
    assert "It changes what is claimed: It presents a possibility as a fact." in prompts[2]


def test_a_statement_whose_paraphrases_all_change_the_meaning_keeps_its_rephrasing(nlp, monkeypatch):
    from karaage import paraphrasing
    from karaage.validation import validate_statement
    excerpt = "The plan could pay for itself in a decade thanks to the savings on imported oil, the expert said."
    rephrased = "The plan could pay for itself in a decade thanks to the savings on imported oil."

    def complete_model(system, user, model_cls, **kwargs):
        if model_cls is paraphrasing.MeaningCheck:
            return model_cls(difference="It presents a possibility as a fact.", same_meaning="no")
        return model_cls(rephrased_statement="Cheaper oil imports will repay the scheme within ten years.")

    monkeypatch.setattr(paraphrasing.llm, "complete_model", complete_model)
    overlap = paraphrasing.PhrasingOverlap(nlp)
    statement = {"id": 0, "excerpt": excerpt, "rephrased_statement": rephrased,
                 "rephrased_overlap": overlap.measure(rephrased, excerpt)}
    paraphrasing.paraphrase_statements([statement], FakeEmbeddings(), overlap)
    paraphrasing.record_final_versions([statement])
    assert statement["paraphrase_failed"] and not statement["paraphrased"] and statement["final_text"] == rephrased
    statement.update(in_text="yes", actor_correct="yes")
    assert validate_statement(statement) == (False, "too similar to source")


ANSWER = {"content": '{"a"', "finish_reason": "length", "usage": None, "provider": None}


def failing_on_an_answer(*args, **kwargs):
    error = ValueError("The answer was cut off by the token limit (max_tokens=8000).")
    error.answer = ANSWER
    raise error


def test_a_failed_excerpt_keeps_its_answer(monkeypatch):
    monkeypatch.setattr(extraction.llm, "complete_json", failing_on_an_answer)
    excerpts = [{"text": "x" * 300, "segments": [0], "runs": [["Ann", "x" * 300]],
                 "actor_pcts": {"Ann": 100.0}, "actor_chars": {"Ann": 300}}]
    _, errors = extraction.extract_statements(excerpts, "main point")
    assert errors[0]["answer"] == ANSWER


def test_each_statement_of_a_failed_rephrasing_batch_keeps_the_answer(monkeypatch):
    monkeypatch.setattr(rephrasing.llm, "complete_model", failing_on_an_answer)
    monkeypatch.setattr(rephrasing.llm, "context_tokens", lambda: 8000)
    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0} for n in range(3)]
    monkeypatch.setattr(rephrasing, "make_batch_prompt", lambda *args: "prompt")
    result = rephrasing.rephrase_statements(statements, [], "main point")
    assert [s["rephrasing_answer"] for s in result] == [ANSWER] * 3
    assert all(s["rephrasing_error"].startswith("ValueError: The answer was cut off") for s in result)


def test_the_topic_anchor_is_sent_only_when_given(monkeypatch):
    # Without an anchor, rephrasing sends what it sent before #88.
    sent = []
    def recording_call(system, user, model_cls, *, max_tokens, **kwargs):
        sent.append((system, user))
        raise RuntimeError("stop here")
    monkeypatch.setattr(rephrasing.llm, "complete_model", recording_call)
    monkeypatch.setattr(rephrasing.llm, "context_tokens", lambda: 8000)
    statements = [{"id": 0, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0}]

    rephrasing.rephrase_statements([dict(s) for s in statements], [{"text": "P"}], "main point")
    rephrasing.rephrase_statements([dict(s) for s in statements], [{"text": "P"}], "main point", "Cheese and its making.")
    (system, user), (system_anchored, user_anchored) = sent
    assert system == rephrasing.SYSTEM_PROMPT_REPHRASING and "topic anchor" not in system
    assert "<topic_anchor>" not in user
    assert rephrasing.ANCHOR_RULE in system_anchored and "and the topic anchor:" in system_anchored
    assert "<topic_anchor>\nCheese and its making.\n</topic_anchor>" in user_anchored


def test_a_failed_validation_keeps_its_answer(monkeypatch):
    monkeypatch.setattr(validation.llm, "complete_model", failing_on_an_answer)
    monkeypatch.setattr(validation.llm, "context_tokens", lambda: 8000)
    statements = [{"id": 0, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0, "final_text": "T.",
                   "batch": 0, "context_span": [0, 0]}]
    assert run_validation(statements, [{"text": "P"}])[0]["validation_answer"] == ANSWER


def test_each_step_sends_the_output_limit_of_its_schema(monkeypatch):
    # Sized to the longest answer the schema allows, not to the context (#49).
    from karaage import paraphrasing
    sent = []
    def recording_call(system, user, model_cls, *, max_tokens, **kwargs):
        sent.append(max_tokens)
        raise RuntimeError("stop here")
    for module in (rephrasing, paraphrasing, validation):
        monkeypatch.setattr(module.llm, "complete_model", recording_call)
    monkeypatch.setattr(rephrasing, "make_batch_prompt", lambda *args: "prompt")
    monkeypatch.setattr(rephrasing.llm, "context_tokens", lambda: 8000)

    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0} for n in range(7)]
    rephrasing.rephrase_statements(statements, [], "main point")
    assert sent == [4 * 400, 3 * 400]   # batches of 4 and 3 statements

    sent.clear()
    rephrased = [{**{k: v for k, v in s.items() if not k.startswith("rephrasing_")}, "final_text": "T."}
                 for s in statements]
    run_validation(rephrased, [{"text": "P"}])
    assert sent == [4 * 100, 3 * 100]   # the same batches

    sent.clear()
    try:
        initial = {"rouge2": 0.9, "rouge2_all": 0.9, "copied_run": 2, "copied_stretch": "a statement"}
        paraphrasing._paraphrase_text("A statement.", initial, "An excerpt.", None, None, paraphrasing.ParaphraseResult)
    except RuntimeError:
        pass
    assert sent == [1000]


def test_validation_checks_the_final_text_with_the_rephrasing_context(monkeypatch):
    # The statement as the output gives it, in rephrasing's batches, with the same excerpts (#82).
    from karaage.rephrasing import EXCERPT_CONTEXT_OFFSET
    prompts = []
    def complete_model(system, user, model_cls, **kwargs):
        prompts.append(user)
        return model_cls(**{name: {"in_text": "yes", "actor_correct": "no"} for name in model_cls.model_fields})
    monkeypatch.setattr(validation.llm, "complete_model", complete_model)
    excerpts = [{"text": f"Excerpt {i}."} for i in range(12)]
    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 5,
                   "final_text": f"Final text {n}.", "batch": n // 4,
                   "context_span": [5 - EXCERPT_CONTEXT_OFFSET, 5 + EXCERPT_CONTEXT_OFFSET]} for n in range(5)]
    statements[4] = {**statements[4], "rephrasing_error": "ValueError: cut off"}   # the second batch failed
    validated = run_validation(statements, excerpts)
    assert len(prompts) == 1   # one call for the first batch, none for the failed one
    assert all(f"Final text {n}." in prompts[0] for n in range(4))
    shown = {i for i in range(12) if f"Excerpt {i}." in prompts[0]}
    assert shown == set(range(5 - EXCERPT_CONTEXT_OFFSET, 6 + EXCERPT_CONTEXT_OFFSET))
    assert [(s["in_text"], s["actor_correct"]) for s in validated] == [("yes", "no")] * 4 + [(None, None)]


def test_each_statement_of_a_failed_validation_batch_keeps_the_error(monkeypatch):
    monkeypatch.setattr(validation.llm, "complete_model", failing_on_an_answer)
    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt": "P", "excerpt_index": 0,
                   "final_text": "T.", "batch": 0, "context_span": [0, 0]} for n in range(3)]
    validated = apply_validation_filter(run_validation(statements, [{"text": "P"}]))
    assert [(s["valid"], s["invalid_reason"], s["validation_answer"]) for s in validated] == [
        (False, "validation error", ANSWER)] * 3


def plan(monkeypatch, excerpt_indexes, budget_for):
    """Plan the batches of statements from the given excerpts, out of 20 excerpts of 400 characters,
    with a context of `budget_for(needed)` tokens, where `needed(batch, offset)` estimates a batch's call."""
    monkeypatch.setattr(rephrasing, "SYSTEM_PROMPT_REPHRASING", "")
    excerpts = [{"text": f"{i:02d}" + "x" * 398} for i in range(20)]
    statements = [{"id": n, "actor": "Ann", "statement": "S", "excerpt_index": e} for n, e in enumerate(excerpt_indexes)]

    def needed(batch, offset):
        span = rephrasing.context_span(batch, len(excerpts), offset)
        prompt = rephrasing.make_batch_prompt(batch, excerpts, "main point", span)
        return rephrasing.estimate_tokens(prompt) + rephrasing.MAX_TOKENS_PER_STATEMENT * len(batch)
    monkeypatch.setattr(rephrasing.llm, "context_tokens", lambda: budget_for(statements, needed))
    return [([s["id"] for s in batch], span) for batch, span in rephrasing.plan_batches(statements, excerpts, "main point")]


def test_a_batch_that_fits_keeps_its_whole_context(monkeypatch):
    assert plan(monkeypatch, [5, 6], lambda st, needed: needed(st, 3)) == [([0, 1], [2, 9])]


def test_a_batch_too_long_for_the_context_gets_a_narrower_context(monkeypatch):
    assert plan(monkeypatch, [5, 6], lambda st, needed: needed(st, 1)) == [([0, 1], [4, 7])]


def test_a_batch_too_long_even_without_context_is_split(monkeypatch):
    # Statements far apart: the batch's own span holds every excerpt between them.
    budget = lambda st, needed: max(needed([st[0]], 3), needed([st[1]], 3))
    assert plan(monkeypatch, [2, 17], budget) == [([0], [0, 5]), ([1], [14, 19])]
