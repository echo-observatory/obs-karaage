"""Step 8, articulation with the topic anchor (#105), with scripted answers (no LLM needed)."""

import pytest

from karaage import articulation
from karaage.articulation import Check, Connection, Shown, articulate, articulate_statement

ANCHOR = "The discussion is about cheese: cheesemakers, the milk they use and the cheeses they make."
EXCERPTS = [{"text": "The dairy closed in May."},
            {"text": "Farmers in the valley sold their milk to the dairy, which made a hard cheese."},
            {"text": "The mayor spoke at the opening of the new library."}]


def statement(**fields):
    return {"id": 0, "actor": "Ann", "rephrased_statement": "The valley's farmers must find new buyers.",
            "excerpt_index": 1, "context_span": [0, 2], "valid": True, **fields}


def scripted(monkeypatch, *answers):
    """Answer the step's calls in order, and record what each was sent."""
    answers, sent = list(answers), []
    def complete_model(system, user, model_cls, *, max_tokens, **kwargs):
        sent.append((system, user, model_cls))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, model_cls)
        return answer
    monkeypatch.setattr(articulation.llm, "complete_model", complete_model)
    return sent


def test_a_statement_that_shows_its_link_is_explicit_after_one_call(monkeypatch):
    sent = scripted(monkeypatch, Shown(shown_in_statement="yes"))
    result = articulate_statement(statement(), EXCERPTS, "Dairy closes", "The dairy closed.", ANCHOR)
    assert result == {"category": "explicit", "connection": None, "quote": None, "attempts": []}
    ((system, user, _),) = sent
    # Judged from the anchor and the statement alone, without the article.
    assert system == articulation.SYSTEM_PROMPT_SHOWN
    assert ANCHOR in user and "The valley's farmers" in user and "dairy" not in user.lower()


def test_a_substantive_connection_with_its_quote_found_is_text(monkeypatch):
    quote = "Farmers in the valley sold their milk to the dairy, which made a hard cheese"
    sent = scripted(monkeypatch, Shown(shown_in_statement="no"),
                    Connection(subject="farmers", text_quote=quote,
                               connection="The farmers sold their milk to a dairy that made cheese."),
                    Check(reason="Concrete.", verdict="substantive"))
    result = articulate_statement(statement(), EXCERPTS, "Dairy closes", "The dairy closed.", ANCHOR)
    assert (result["category"], result["quote"]) == ("text", quote)
    assert result["connection"] == "The farmers sold their milk to a dairy that made cheese."
    assert result["attempts"] == [{"connection": result["connection"], "quote": quote,
                                   "verdict": "substantive", "reason": "Concrete."}]
    # Articulation sees the title, the main point and the window, the statement's excerpt marked.
    articulation_user = sent[1][1]
    assert "TITLE: Dairy closes" in articulation_user and "MAIN POINT: The dairy closed." in articulation_user
    assert "[EXCERPT 2 (the statement comes from this one)]" in articulation_user and "[EXCERPT 3]" in articulation_user


def test_a_quote_not_found_in_the_source_is_general_knowledge(monkeypatch):
    scripted(monkeypatch, Shown(shown_in_statement="no"),
             Connection(subject="farmers", text_quote="Farmers make cheese from their own milk",
                        connection="Dairy farmers supply the milk that cheese is made from."),
             Check(reason="Concrete.", verdict="substantive"))
    result = articulate_statement(statement(), EXCERPTS, "Dairy closes", "", ANCHOR)
    assert (result["category"], result["quote"]) == ("general_knowledge", None)
    assert result["attempts"][0]["quote"] == "Farmers make cheese from their own milk"


def test_a_shallow_connection_is_written_again_once(monkeypatch):
    sent = scripted(monkeypatch, Shown(shown_in_statement="no"),
                    Connection(subject="farmers", text_quote="", connection="Farming is part of the cheese world."),
                    Check(reason="A category.", verdict="shallow"),
                    Connection(subject="farmers", text_quote="", connection="Farmers supply milk for cheese."),
                    Check(reason="Concrete.", verdict="substantive"))
    result = articulate_statement(statement(), EXCERPTS, "Dairy closes", "", ANCHOR)
    assert result["category"] == "general_knowledge"
    assert [a["verdict"] for a in result["attempts"]] == ["shallow", "substantive"]
    retry = sent[3][1]
    assert "rejected as shallow: Farming is part of the cheese world." in retry and "Reason: A category." in retry


def test_two_rejected_connections_make_it_unarticulable(monkeypatch):
    scripted(monkeypatch, Shown(shown_in_statement="no"),
             Connection(subject="library", text_quote="", connection="Libraries hold cheese books."),
             Check(reason="Invented.", verdict="shallow"),
             Connection(subject="library", text_quote="", connection="The library is in the same town."),
             Check(reason="Shared place only.", verdict="invalid"))
    result = articulate_statement(statement(), EXCERPTS, "", "", ANCHOR)
    assert (result["category"], result["connection"], result["quote"]) == ("unarticulable", None, None)
    assert [a["verdict"] for a in result["attempts"]] == ["shallow", "invalid"]


def test_no_connection_found_makes_it_unarticulable_without_a_check(monkeypatch):
    sent = scripted(monkeypatch, Shown(shown_in_statement="no"),
                    Connection(subject="library", text_quote="", connection=" "))
    result = articulate_statement(statement(), EXCERPTS, "", "", ANCHOR)
    assert result["category"] == "unarticulable" and len(sent) == 2
    assert result["attempts"] == [{"connection": "", "quote": "", "verdict": None, "reason": None}]


def test_a_connection_judged_already_shown_makes_it_explicit(monkeypatch):
    scripted(monkeypatch, Shown(shown_in_statement="no"),
             Connection(subject="farmers", text_quote="", connection="Farmers sell milk."),
             Check(reason="The statement says it.", verdict="already_shown"))
    result = articulate_statement(statement(), EXCERPTS, "", "", ANCHOR)
    assert (result["category"], result["connection"]) == ("explicit", None)
    assert len(result["attempts"]) == 1


def test_only_valid_statements_are_articulated_and_a_failure_keeps_the_statement(monkeypatch):
    sent = scripted(monkeypatch, RuntimeError("backend down"))
    statements = [statement(), statement(id=1, valid=False)]
    result = articulate(statements, EXCERPTS, "", "", ANCHOR)
    assert len(sent) == 1
    assert [s["articulation"] for s in result] == [None, None]
    assert result[0]["articulation_error"] == "RuntimeError: backend down" and result[0]["valid"]
    assert "articulation_error" not in result[1]


@pytest.mark.parametrize("quote, found", [("“Farmers in the valley”", True), ("farmers  IN the\nvalley", True),
                                          ("farmers on the hill", False)])
def test_quotes_are_matched_loosely(quote, found):
    source = articulation.norm(" ".join(e["text"] for e in EXCERPTS))
    assert (articulation.norm(quote) in source) is found
