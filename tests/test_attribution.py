"""Range resolution: overlapping and nested attribution ranges (moved from attribution.py)."""

from karaage.output import snapshot_kind
from karaage.attribution import (ACTOR_KINDS, ATTRIBUTION_SCHEMA, MAX_ALIASES, MAX_RANGES, MAX_ACTORS, AttributionResult,
                                 Actor, normalize_answer, resolve_actor_ranges,
                                 without_leading_the)


def test_range_resolution():
    # ============================================================
    # Tests for resolve_actor_ranges
    # ============================================================
    # All test segments are exactly 10 characters long, so:
    #   char_len(a, b) == (b - a + 1) * 10
    # This makes expected character counts trivial to verify by hand.

    _S = "XXXXXXXXXX"  # 10-char placeholder
    test_segments = [{"id": i, "text": _S, "start": i * 10, "end": (i + 1) * 10 - 1} for i in range(150)]

    # ------------------------------------------------------------------
    # Craft a set of actors that exercises every branch of the algorithm.
    # ------------------------------------------------------------------
    _test_actors = {

        # ---- STAGE 1a: same-actor gap merge (gap < threshold) --------
        # Gap between [0,3] and [5,9] is segment 4 alone = 10 chars < 100.
        # Expected: merged to [[0,9]]
        "0": Actor(canonical_name="Alice",  aliases=[], segments=[[0, 3], [5, 9]]),

        # ---- STAGE 1b: same-actor overlap merge ----------------------
        # [20,27] and [23,30] overlap at segments 23-27.
        # Expected: merged to [[20,30]]
        "1": Actor(canonical_name="Bob",    aliases=[], segments=[[20, 27], [23, 30]]),

        # ---- STAGE 2: cross-actor partial overlap --------------------
        # Carol=[40,48], Dave=[45,55]
        #   L = [40,44] = 5 segs = 50 chars
        #   O = [45,48] = 4 segs = 40 chars   ← minimum drop
        #   R = [49,55] = 7 segs = 70 chars
        # Both opt2 and opt3 drop O (40 chars, tie).  opt3 wins (prefer
        # trimming R2, key bit = prefers_trim_r1=0).
        # opt3: Carol stays [40,48], Dave → [49,55]
        "2": Actor(canonical_name="Carol",  aliases=[], segments=[[40, 48]]),
        "3": Actor(canonical_name="Dave",   aliases=[], segments=[[45, 55]]),

        # ---- STAGE 3: cross-actor nesting, keep smaller --------------
        # Eve=[60,79] = 200 chars (outer), Frank=[65,70] = 60 chars (inner).
        # Frank is smaller → discard Eve.
        # Expected: Eve removed, Frank keeps [[65,70]]
        "4": Actor(canonical_name="Eve",    aliases=[], segments=[[60, 79]]),
        "5": Actor(canonical_name="Frank",  aliases=[], segments=[[65, 70]]),

        # ---- STAGE 3: multi-level nesting (three actors) -------------
        # Grace=[80,99]=200ch > Henry=[83,96]=140ch > Iris=[86,92]=70ch
        # Iteration 1: Grace contains Henry → discard Grace (larger).
        # Iteration 2: Henry contains Iris  → discard Henry (larger).
        # Expected: Grace and Henry removed, Iris keeps [[86,92]]
        "6": Actor(canonical_name="Grace",  aliases=[], segments=[[80, 99]]),
        "7": Actor(canonical_name="Henry",  aliases=[], segments=[[83, 96]]),
        "8": Actor(canonical_name="Iris",   aliases=[], segments=[[86, 92]]),

        # ---- STAGE 3: tie-break (identical ranges, lower index wins) ---
        # Kim and Leo both have [110,115] = 60 chars each.
        # Tie broken by list index: 9 < 10 → Kim wins.
        # Expected: Leo removed, Kim keeps [[110,115]]
        "9":  Actor(canonical_name="Kim",   aliases=[], segments=[[110, 115]]),
        "10": Actor(canonical_name="Leo",   aliases=[], segments=[[110, 115]]),

        # ---- STAGE 1c: same-actor gap NOT merged (gap == threshold) --
        # Gap between [120,124] and [135,139] = segs 125-134 = 100 chars.
        # Condition is strictly < 100, so 100 chars == threshold → NOT merged.
        # Expected: [[120,124],[135,139]] unchanged
        "11": Actor(canonical_name="Mike",  aliases=[], segments=[[120, 124], [135, 139]]),
    }

    test_input  = AttributionResult(actors=list(_test_actors.values()))
    test_output = resolve_actor_ranges(test_input, test_segments, merge_gap_threshold=100)

    # ------------------------------------------------------------------
    # Helper: return the ranges for an actor by name, or None if removed.
    # ------------------------------------------------------------------
    def _ranges(res: AttributionResult, name: str):
        for actor in res.actors:
            if actor.canonical_name == name:
                return actor.segments
        return None

    # ------------------------------------------------------------------
    # Assertions — one per scenario.
    # ------------------------------------------------------------------
    assert _ranges(test_output, "Alice")  == [[0, 9]],               f"Alice: {_ranges(test_output, 'Alice')}"
    assert _ranges(test_output, "Bob")    == [[20, 30]],              f"Bob: {_ranges(test_output, 'Bob')}"
    assert _ranges(test_output, "Carol")  == [[40, 48]],              f"Carol: {_ranges(test_output, 'Carol')}"
    assert _ranges(test_output, "Dave")   == [[49, 55]],              f"Dave: {_ranges(test_output, 'Dave')}"
    assert _ranges(test_output, "Eve")    is None,                    "Eve should have been removed"
    assert _ranges(test_output, "Frank")  == [[65, 70]],              f"Frank: {_ranges(test_output, 'Frank')}"
    assert _ranges(test_output, "Grace")  is None,                    "Grace should have been removed"
    assert _ranges(test_output, "Henry")  is None,                    "Henry should have been removed"
    assert _ranges(test_output, "Iris")   == [[86, 92]],              f"Iris: {_ranges(test_output, 'Iris')}"
    assert _ranges(test_output, "Kim")    == [[110, 115]],            f"Kim: {_ranges(test_output, 'Kim')}"
    assert _ranges(test_output, "Leo")    is None,                    "Leo should have been removed"
    assert _ranges(test_output, "Mike")   == [[120, 124], [135, 139]], f"Mike: {_ranges(test_output, 'Mike')}"


def test_schema_bounds_every_list():
    # Unbounded lists let a looping model generate until the token limit (articles 11, 17 and 24).
    actors = ATTRIBUTION_SCHEMA["properties"]["sources"]   # the answer format calls actors "sources"
    actor = actors["items"]["properties"]
    assert actors["maxItems"] == MAX_ACTORS and actor["passages"]["maxItems"] == MAX_RANGES
    passage = actor["passages"]["items"]["properties"]
    assert passage["segments"]["minItems"] == passage["segments"]["maxItems"] == 2
    assert actor["other"]["maxItems"] == MAX_ALIASES


def test_passages_become_ranges():
    # The answer gives a cue with each range (#53); the actor keeps the ranges only.
    answer = ('{"sources": [{"main": "Ann", "other": [], "kind": "person", "passages": '
              '[{"cue": 6, "segments": [4, 5]}, {"cue": null, "segments": [9, 9]}]}]}')
    actor, = AttributionResult.model_validate_json(answer).actors
    assert actor.segments == [[4, 5], [9, 9]]


def test_normalize_answer():
    # Ranges as a backend that ignores the schema may return them (pre-1.1.0 runs crashed on these).
    raw = AttributionResult(actors=[
        Actor(canonical_name="Ann", aliases=[], segments=[[4], [6, 8]]),
        Actor(canonical_name="Bob", aliases=[], segments=[[]]),
        Actor(canonical_name="Cy", aliases=[], segments=[[10, 12, 14]]),
    ])
    normalized = normalize_answer(raw)
    assert [s.segments for s in normalized.actors] == [[[4, 4], [6, 8]], [], [[10, 10], [12, 12], [14, 14]]]

    segments = [{"id": i, "text": "XXXXXXXXXX", "start": i * 10, "end": (i + 1) * 10} for i in range(20)]
    resolved = resolve_actor_ranges(normalized, segments)
    assert {s.canonical_name: s.segments for s in resolved.actors} == {"Ann": [[4, 8]], "Cy": [[10, 14]]}


def test_a_leading_the_leaves_the_canonical_name():
    assert without_leading_the("The Observer", "organisation") == "Observer"
    assert without_leading_the("the  Bajan Dream Project", "organisation") == "Bajan Dream Project"
    assert without_leading_the("The study", "document") == "study"
    assert without_leading_the("Therapists United", "organisation") == "Therapists United"
    assert without_leading_the("Theodore Roe", "person") == "Theodore Roe"
    assert without_leading_the("The Rock", "person") == "The Rock"
    assert without_leading_the("The", "organisation") == "The"
    # The same actor with and without "The" becomes one.
    raw = AttributionResult(actors=[
        Actor(canonical_name="The Observer", aliases=[], kind="organisation", segments=[[1, 2]]),
        Actor(canonical_name="Observer", aliases=["Obs"], descriptions=["the paper"], kind="organisation", segments=[[5, 5]]),
    ])
    actor, = normalize_answer(raw).actors
    assert (actor.canonical_name, actor.aliases, actor.descriptions, actor.segments) == (
        "Observer", ["Obs"], ["the paper"], [[1, 2], [5, 5]])


def test_repeated_actors_and_aliases_are_merged():
    # A looping model may list the same actor again and again (article 24).
    raw = AttributionResult(actors=[
        Actor(canonical_name="Ann", aliases=["A.", "we", "A."], descriptions=["a nurse"], segments=[[1, 2]]),
        Actor(canonical_name="Bob", aliases=[], segments=[[5, 5]]),
        Actor(canonical_name="Ann", aliases=["Dr Ann"], descriptions=["a nurse", "the head of ward"], segments=[[1, 2], [8, 9]]),
    ])
    merged = normalize_answer(raw)
    assert merged.actors[0].descriptions == ["a nurse", "the head of ward"]
    assert [(s.canonical_name, s.aliases, s.segments) for s in merged.actors] == [
        ("Ann", ["A.", "we", "Dr Ann"], [[1, 2], [1, 2], [8, 9]]),
        ("Bob", [], [[5, 5]]),
    ]


def test_kind_survives_normalization_merging_and_resolution():
    raw = AttributionResult(actors=[
        Actor(canonical_name="Ann", aliases=[], kind="person", segments=[[1, 2]]),
        Actor(canonical_name="Ann", aliases=["A."], kind=None, segments=[[3, 3]]),
        Actor(canonical_name="Acme", aliases=[], kind="organisation", segments=[[8, 9]]),
    ])
    segments = [{"id": i, "text": "XXXXXXXXXX", "start": i * 10, "end": (i + 1) * 10} for i in range(12)]
    resolved = resolve_actor_ranges(normalize_answer(raw), segments)
    assert {s.canonical_name: s.kind for s in resolved.actors} == {"Ann": "person", "Acme": "organisation"}
    actor = ATTRIBUTION_SCHEMA["properties"]["sources"]["items"]
    assert "kind" in actor["required"] and actor["properties"]["kind"]["enum"] == ACTOR_KINDS


def test_kinds_follow_the_snapshot_specification():
    assert [snapshot_kind(k) for k in ("person", "organisation", "document", "unknown", None)] == [
        "person", "organisation", None, None, None]


# Split after an unusable answer (#48), with a stubbed LLM.

import json
import re

import httpx
import openai
import pytest

from karaage import attribution, llm


def sentences(n):
    """Segments that each end a sentence, as attribution receives them."""
    return [{"id": i, "text": f"Sentence {i}. ", "start": i * 13, "end": (i + 1) * 13} for i in range(n)]


def answer_for(prompt, parse):
    """Attribute every segment of the prompt to Ann, as a model would."""
    ids = [int(i) for i in re.findall(r"^\[(\d+)\]", prompt, re.MULTILINE)]
    return parse(json.dumps({"sources": [
        {"main": "Ann", "other": [], "kind": "person", "segments": [[ids[0], ids[-1]]]}]}))


def cut_off():
    error = ValueError("The answer was cut off by the token limit (max_tokens=2500).")
    error.answer = {"content": '{"sources": [', "finish_reason": "length", "usage": None, "provider": None}
    return error


def http_error(cls, status):
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    return cls("refused", response=httpx.Response(status, request=request), body=None)


def stub(monkeypatch, error, longer_than=None, context_tokens=8000):
    """The LLM raises `error` on any prompt with more than `longer_than` segments
    (all of them when None), and answers the others. The profile's context is `context_tokens`."""
    calls = []

    def complete_json(system, prompt, schema, *, parse, **kwargs):
        n = len(re.findall(r"^\[\d+\]", prompt, re.MULTILINE))
        calls.append(n)
        if longer_than is None or n > longer_than:
            raise error
        return answer_for(prompt, parse)
    monkeypatch.setattr(attribution.llm, "complete_json", complete_json)
    monkeypatch.setattr(attribution.llm, "context_tokens", lambda: context_tokens)
    return calls


@pytest.mark.parametrize("error", [
    cut_off(),
    http_error(openai.BadRequestError, 400),
    type("BadRequestError", (llm.RecordedError,), {})("refused"),   # as replay raises it
], ids=["cut-off", "http-400", "http-400-replayed"])
def test_a_range_whose_answer_cant_be_used_is_split(monkeypatch, error):
    calls = stub(monkeypatch, error, longer_than=5)
    splits = []
    result = attribution.run_attribution(sentences(8), 0, 7, splits)
    assert calls == [8, 5, 3]   # split after segment 4, the middle
    assert [(a.canonical_name, a.segments) for a in result.actors] == [("Ann", [[0, 4], [5, 7]])]
    assert [(s["reason"], s["start"], s["end"], s["mid"]) for s in splits] == [("unusable-answer", 0, 7, 4)]
    assert splits[0]["error"].startswith(type(error).__name__)
    html = attribution.attribution_monitoring_html(result, sentences(8), "model", splits)
    assert "Attributed in parts" in html and "Segments 0–7, split at segment 4: unusable answer" in html


def test_a_text_longer_than_the_context_is_split_before_any_call(monkeypatch):
    segments = sentences(200)
    prompt = attribution.build_prompt(attribution.format_segments_range(segments, 0, 199))
    whole = attribution.estimate_tokens(attribution.SYSTEM_PROMPT_ATTRIBUTION + prompt) + attribution.RESERVED_TOKENS_ATTRIBUTION
    calls = stub(monkeypatch, cut_off(), longer_than=200, context_tokens=whole - 1)   # no answer fails
    splits = []
    result = attribution.run_attribution(segments, 0, 199, splits)
    assert len(calls) == 2 and sum(calls) == 200   # each half in one call
    assert [(s["reason"], s["start"], s["end"], s["error"]) for s in splits] == [("context", 0, 199, None)]
    html = attribution.attribution_monitoring_html(result, segments, "model", splits)
    assert f"Segments 0–199, split at segment {splits[0]['mid']}: too long for the context" in html
    actor, = result.actors   # the halves' actors are merged by name
    assert actor.canonical_name == "Ann" and len(actor.segments) == 2


def test_a_range_that_cant_be_split_still_fails(monkeypatch):
    calls = stub(monkeypatch, cut_off())
    with pytest.raises(ValueError, match="cut off"):
        attribution.run_attribution(sentences(1), 0, 0)
    assert calls == [1]


def test_splitting_goes_down_to_single_segments(monkeypatch):
    calls = stub(monkeypatch, cut_off())
    with pytest.raises(ValueError, match="cut off"):
        attribution.run_attribution(sentences(2), 0, 1)
    assert calls == [2, 1]   # split once, then the first half fails and can't be split


def test_splitting_stops_after_three_levels(monkeypatch):
    # A model that fails at every size costs 1 + 2 + 4 + 8 calls, not two per segment.
    calls = stub(monkeypatch, cut_off(), context_tokens=100_000)
    with pytest.raises(ValueError, match="cut off"):
        attribution.run_attribution(sentences(100), 0, 99)
    assert len(calls) == 4 and calls[-1] < 20   # one part per level, failing on the first part of each


@pytest.mark.parametrize("error", [
    http_error(openai.PermissionDeniedError, 403),
    type("PermissionDeniedError", (llm.RecordedError,), {})("key limit"),
    RuntimeError("backend down"),
], ids=["http-403", "http-403-replayed", "other"])
def test_other_errors_are_not_split(monkeypatch, error):
    calls = stub(monkeypatch, error)
    with pytest.raises(type(error)):
        attribution.run_attribution(sentences(8), 0, 7)
    assert calls == [8]


def test_the_split_leaves_segments_on_both_sides():
    # Only the last segment ends a sentence: splitting there would send the same range again.
    segments = [{"id": i, "text": t, "start": 0, "end": 0} for i, t in enumerate(["a", "b", "c", "d."])]
    assert attribution.find_split(segments, 0, 3) < 3
    # No sentence end at all, in a range of two segments: the fallback, the middle, is the last one.
    segments = [{"id": i, "text": t, "start": 0, "end": 0} for i, t in enumerate(["a", "b"])]
    assert attribution.find_split(segments, 0, 1) == 0



def test_ranges_are_not_joined_across_the_actors_cue():
    # "…" said Ann. "…": the cue between the two parts of the quote stays out (#76).
    segments = [{"id": i, "text": "x" * 20, "start": 20 * i, "end": 20 * (i + 1)} for i in range(4)]
    answer = AttributionResult.model_validate({"sources": [
        {"main": "Ann", "other": [], "kind": "person",
         "passages": [{"cue": 1, "segments": [0, 0]}, {"cue": 1, "segments": [2, 3]}]},
        {"main": "Bob", "other": [], "kind": "person", "passages": [{"cue": None, "segments": [0, 0]}]},
    ]})
    assert answer.actors[0].cues == [1, 1] and "cues" not in answer.actors[0].model_dump()
    resolved = resolve_actor_ranges(AttributionResult(actors=answer.actors[:1]), segments)
    assert resolved.actors[0].segments == [[0, 0], [2, 3]]
    without_cue = AttributionResult(actors=[Actor(canonical_name="Ann", aliases=[], segments=[[0, 0], [2, 3]])])
    assert resolve_actor_ranges(without_cue, segments).actors[0].segments == [[0, 3]]


@pytest.mark.parametrize("passage, ranges", [
    ({"cue": 3, "segments": [1, 3]}, [[1, 2]]),             # the cue ends the range
    ({"cue": 1, "segments": [1, 3]}, [[2, 3]]),             # the cue starts it
    ({"cue": 2, "segments": [1, 3]}, [[1, 1], [3, 3]]),     # "…" said X. "…": split in two
    ({"cue": 2, "segments": [2, 2]}, [[2, 2]]),             # the cue and the words share a segment
    ({"cue": 5, "segments": [1, 3]}, [[1, 3]]),             # the cue is outside the range
    ({"cue": None, "segments": [1, 3]}, [[1, 3]]),          # no cue
    ({"cue": 2, "segments": [1, 2, 4]}, [[1, 1], [4, 4]]),  # a list of single segments
])
def test_the_passages_cue_leaves_its_range(passage, ranges):
    # #79
    answer = AttributionResult.model_validate({"sources": [
        {"main": "Ann", "other": [], "kind": "person", "passages": [passage]}]})
    assert normalize_answer(answer).actors[0].segments == ranges
