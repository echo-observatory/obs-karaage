"""Segmentation and excerpts on the test dataset and on inputs that used to crash (no LLM needed)."""

import pytest

from conftest import ARTICLE_IDS
from karaage.attribution import Actor, AttributionResult
from karaage.excerpts import step_3_excerpts
from karaage.segmentation import segment_text, step_1_segment


def assert_lossless(text, segments):
    assert "".join(s["text"] for s in segments) == text
    assert all(text[s["start"]:s["end"]] == s["text"] for s in segments)
    assert [s["id"] for s in segments] == list(range(len(segments)))


@pytest.mark.parametrize("article_id", ARTICLE_IDS)
def test_segmentation_and_excerpts(article_id, articles, nlp):
    text = articles[article_id]["text"]
    failures = []
    segments = segment_text(text, nlp, failures=failures)
    assert_lossless(text, segments)

    # benepar used to fail on every sentence ending in whitespace (the last of each paragraph),
    # which then stayed unsplit.
    assert not [f for f in failures if f["text"] != f["text"].rstrip()]

    # Excerpts cover every segment exactly once, in order. The middle third is
    # attributed to one actor so that excerpts have two actors to separate.
    third = len(segments) // 3
    attribution = AttributionResult(actors=[Actor(canonical_name="Ann", aliases=[], segments=[[third, 2 * third]])])
    excerpts, _ = step_3_excerpts(segments, attribution)
    assert [i for p in excerpts for i in p["segments"]] == [s["id"] for s in segments]


@pytest.mark.parametrize("text", [
    # Over benepar's limit of 512 sub-word tokens: used to raise ValueError.
    "The minister said that " + "the new rules on file sharing will change how people use the internet and " * 45 + "nothing else.",
    # Nothing to parse: used to raise StopIteration.
    " \n\n \n",
])
def test_inputs_that_used_to_crash(text, nlp):
    segments, _ = step_1_segment(text, nlp)
    assert_lossless(text, segments)


def segment_texts(text, nlp):
    segments = segment_text(text, nlp)
    assert_lossless(text, segments)
    return [s["text"].strip() for s in segments]


@pytest.mark.parametrize("text, expected", [
    # A cue and a quote: the words start at the quotation mark (#76). Invented text.
    ('According to Anna Berg, "The farms will close within a year."',
     ["According to Anna Berg,", '"The farms will close within a year."']),
    # A cue after the words, with its modifiers.
    ("The plan is flawed, said Anna Berg, director of the farmers' association, in a statement.",
     ["The plan is flawed,", "said Anna Berg, director of the farmers' association, in a statement."]),
    # A reporting verb's clause deep in the tree, with its "that" moved to the cue.
    ('The newspaper had a story which was about the discovery and revealed that the tribe had long been known.',
     ["The newspaper had a story", "which was about the discovery and revealed that", "the tribe had long been known."]),
])
def test_cuts_around_quotes_and_cues(text, expected, nlp):
    assert segment_texts(text, nlp) == expected


def test_the_cue_of_a_verb_such_as_called_ends_at_the_verb(nlp):
    # Its object is what the speaker says; benepar may cut the object further.
    texts = segment_texts("The critic Joyce Miller called the festival a barometer of world politics.", nlp)
    assert texts[0] == "The critic Joyce Miller called"


def test_a_leading_that_moves_only_as_a_complementizer(nlp):
    texts = segment_texts("Smith told the BBC that the deal was dead. That decision was wrong, he said.", nlp)
    assert texts[0] == "Smith told the BBC that" and texts[1] == "the deal was dead."
    assert "That decision was wrong," in texts
