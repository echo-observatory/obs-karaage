import logging
import re
import html as html_lib
import spacy
import benepar   # unused by name, but importing it registers the "benepar" pipe with spaCy
from transformers import T5Tokenizer, T5TokenizerFast

log = logging.getLogger(__name__)


def load_nlp_pipeline() -> spacy.Language:
    # transformers 5.x removed build_inputs_with_special_tokens from T5 tokenizers,
    # but benepar still calls it to locate special-token positions. For T5 it's a no-op.
    def _t5_build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return token_ids_0
    for _cls in (T5Tokenizer, T5TokenizerFast):
        if not hasattr(_cls, 'build_inputs_with_special_tokens'):
            _cls.build_inputs_with_special_tokens = _t5_build_inputs_with_special_tokens
    nlp = spacy.load('en_core_web_md')
    if not nlp.has_pipe('benepar'):
        nlp.add_pipe('benepar', config={'model': 'benepar_en3'})
    return nlp


# ═══════════════════════════════════════════════════════════════════════════════
# SEGMENTATION IN SIX LAYERS
#
# Goal: split text into segments fine enough that each one can be labelled
# with a single actor (the narrator, a named person, etc.), while preserving
# every character so that concatenating all segments reconstructs the original
# text exactly.
#
# Layer 0 — Forced-boundary detection
#   Finds formatting artefacts (section headings merged into body prose)
#   that should always produce a segment boundary.
#
# Layer 1 — Discourse split
#   Splits at colon-introduced direct speech.  This is a discourse-level
#   boundary that the constituency parser cannot reliably detect.
#
# Layer 2 — Clause extraction  (benepar constituency parse)
#   Within each Layer-1 segment, first splits into sentences using spaCy's
#   dependency parser (without benepar), then runs benepar on each sentence
#   individually to find syntactic clause boundaries — the points where the
#   attributed source can change mid-sentence.
#
# Layer 3 — Cuts around quotes and cues  (#76)
#   Cuts at quotation marks, around reporting cues ("said X", "according to Y"),
#   and at the clauses that reporting verbs govern at any depth (found in Layer 2).
#
# Layer 4 — Micro-segment merging
#   Absorbs very short fragments (≤ 2 chars) produced by Layers 2 and 3 into their
#   neighbours, keeping the segment list clean and attribution-friendly.
#
# Layer 5 — A leading "that" goes with the cue  (#76)
#   Moves a segment's leading complementizer "that" to the segment before.
# ═══════════════════════════════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────────────────────────────
# LAYER 0  —  Forced-boundary detection
# ───────────────────────────────────────────────────────────────────────────────
#
# Problem
# -------
# When articles are scraped from HTML, section headings are sometimes merged
# directly into the body text with no separating punctuation.  Example:
#
#   "...a ruling is expected before the summer. Higher fees ahead Under
#    the new agreement, shipping companies..."
#
# "Higher fees ahead" is a section heading.  Without intervention,
# benepar receives an enormous run-on sentence and parses it poorly.
#
# Detection heuristic
# -------------------
# After a sentence-ending period, look for a short phrase where:
#   - the FIRST word starts with a capital letter,
#   - ALL REMAINING words start with a lower-case letter.
# This is "sentence-case" heading style (first word only capitalised).
#
# Two guards prevent common false positives:
#   (a) Exclusion list: words that routinely start a new sentence but are
#       not headings (conjunctions, pronouns, prepositions, articles).
#   (b) Additional-word constraint: every word after the first must begin
#       with a lower-case letter, which blocks proper-noun sequences such as
#       "European Commission" (the second word starts with a capital).
#
# Known limitation
# ----------------
# Headings written as full sentences ("The climate may pay the price") are
# NOT detected, because their additional words look identical to ordinary
# prose.  Reliable detection of those cases requires POS tagging (checking
# for verbs) and is left as a future improvement.

_NOT_HEADING_STARTS = (
    "Because|But|And|Or|While|Since|Although|However|Furthermore|Moreover|"
    "Additionally|In|On|At|By|For|From|As|This|These|That|There|"
    "It|He|She|They|We|You|I|The|A|An"
)

# Breakdown of the pattern:
#   \.\s+               sentence-ending period + whitespace
#   (?!...\b)           guard (a): first word must NOT be in exclusion list
#   (?P<header>         named capture group for the heading phrase
#     [A-Z][a-z]+       first word: one capital + one-or-more lower-case
#     (?:\s+[a-z]\w+)   additional words: each starts with lower-case
#     {1,4}             between 1 and 4 additional words
#   )
#   (?=\s+[A-Z][a-z])   lookahead: what follows is another capitalised word
#                        (the true start of the next sentence)
_FORCED_BOUNDARY_RE = re.compile(
    r'\.\s+'
    r'(?!(?:' + _NOT_HEADING_STARTS + r')\b)'
    r'(?P<header>[A-Z][a-z]+(?:\s+[a-z]\w+){1,4})'
    r'(?=\s+[A-Z][a-z])'
)


def find_forced_boundaries(text):
    """
    Return a list of character positions where a segment boundary must be
    placed regardless of what the parser finds.

    Each position marks the FIRST CHARACTER of the text that follows the
    detected heading — i.e., the start of the next body sentence.
    The heading itself stays attached to the preceding segment.
    """
    boundaries = []
    for m in _FORCED_BOUNDARY_RE.finditer(text):
        # m.end() sits right after the last character of the heading phrase.
        # From there, the text continues with whitespace and then [A-Z].
        # We skip the whitespace to land exactly on the capital letter.
        after_header = text[m.end():]
        leading_space = len(after_header) - len(after_header.lstrip())
        boundaries.append(m.end() + leading_space)
    return boundaries


# ───────────────────────────────────────────────────────────────────────────────
# LAYER 1  —  Discourse split
# ───────────────────────────────────────────────────────────────────────────────
#
# Problem
# -------
# Constituency parsers model SYNTACTIC structure (which phrase contains which),
# but the attribution boundary in colon-introduced direct speech is a
# DISCOURSE-level signal, not a syntactic one:
#
#   X said in a written reply: "It is clear that..."
#
# The colon marks where the reporting clause ends and the quoted content begins.
# The parser sees one sentence and may or may not generate a nested S node
# for the quote — its behaviour is inconsistent for this pattern.
#
# Why not split on every quotation mark?
# ----------------------------------------
# Scare quotes and embedded technical terms appear throughout:
#   the 'protected' areas,  "clear objectives",  "restore"
# These are noun phrases, not attributed speech, so this layer doesn't split there:
# the colon immediately before an opening quote is the reliable discriminator.
# Layer 3 later cuts around every quote, scare quotes included (#76).
#
# Guard against false positives
# -----------------------------
# Colons in clock times ("10:30") and ratios ("2:1") are excluded by
# checking that the character immediately before the colon is not a digit.
#
# Quote characters handled
# ------------------------
#   "  straight double quote (U+0022)
#   "  left curly double quote (U+201C)
#   '  left curly single quote (U+2018)  — used for some direct speech

_COLON_QUOTE_RE = re.compile(
    r'(:\s*)'                    # the colon and any trailing whitespace
    '(?=["“‘])'        # lookahead: straight ", curly ", or curly '
                                 # Non-raw string so \u escapes are resolved.
                                 # (lookahead does not consume the quote character,
                                 #  so it remains at the start of the next segment)
)


def discourse_split(text, forced_boundaries):
    """
    Split `text` into coarse segments at discourse-level boundaries.

    Two kinds of boundaries are applied:
      1. Positions from `forced_boundaries` (Layer 0, section headings).
      2. Positions after a colon that introduces a direct quotation.

    The split is placed AFTER the colon and any following whitespace, so:
      - the reporting clause keeps its colon  →  "X said:"
      - the quoted content starts with the opening quote  →  '"Y..."'

    All characters are preserved; segments reconstruct `text` exactly.

    Returns a list of dicts: {'text': str, 'start': int, 'end': int}
    where start/end are character offsets into the original `text`.
    """
    # Begin with position 0 (start of text is always a boundary) and add
    # any forced positions from Layer 0.
    split_points = {0} | set(forced_boundaries)

    for m in _COLON_QUOTE_RE.finditer(text):
        colon_pos = m.start()

        # Guard: skip colons that are part of a time or ratio.
        if colon_pos > 0 and text[colon_pos - 1].isdigit():
            continue

        # m.end() is right after the colon and whitespace — the opening
        # quote character is the very next character in the text.
        split_points.add(m.end())

    # Sort the split points, then turn adjacent pairs into (start, end) spans.
    split_points = sorted(split_points)

    segments = []
    for i, start in enumerate(split_points):
        end = split_points[i + 1] if i + 1 < len(split_points) else len(text)
        if start < end:                 # defensive: skip zero-length spans
            segments.append({"text": text[start:end], "start": start, "end": end})

    return segments


# ───────────────────────────────────────────────────────────────────────────────
# LAYER 2  —  Clause extraction  (benepar constituency parse)
# ───────────────────────────────────────────────────────────────────────────────
#
# What is a constituency parse?
# ------------------------------
# A constituency parser turns a sentence into a tree where every node is a
# labelled phrase.  Leaf nodes are individual words; internal nodes are
# phrases (NP, VP, PP, …) or clauses (S, SBAR, …).
#
# Clause-level labels we track:
#   S    — declarative clause
#   SBAR — subordinate clause, usually introduced by a complementiser
#           ("that", "which", "because", "whether", …)
#   SINV — inverted clause ("Said the minister:")
#   SQ   — interrogative clause
#
# Two-pass strategy
# -----------------
# benepar is a sentence-level parser: it has no inter-sentence context and
# processes each sentence independently regardless of whether it receives one
# sentence or many.  We exploit this by making the sentence boundary explicit:
#
#   Pass 1 — spaCy alone (benepar disabled) detects sentence boundaries
#             using its dependency parser.
#   Pass 2 — benepar is run on each sentence individually to find the
#             clause-level S/SBAR nodes that mark attribution boundaries.
#
# Running benepar per-sentence also avoids a Python 3.14 retokenizer bug
# that fires when benepar processes multi-sentence input (the retokenizer
# exhausts its offset iterator before the last word and raises AssertionError).
# Sentences where benepar still fails are returned unsplit; any actor
# change within them will be missed downstream.
#
# Trailing-punctuation absorption
# --------------------------------
# A constituency span ends at the last WORD of the clause; the comma (and
# any closing quotation mark) that follows it in the text is NOT included in
# the span.  Without intervention this punctuation ends up at the start of
# the NEXT segment, producing awkward comma-leading fragments such as:
#
#   ',' says Anders Andersen and continues:'
#   ', the council's recommendations are clear.'
#
# To prevent this, after every extracted clause we absorb the immediately
# following "punctuation bridge" — a comma, an optional closing quote, and
# an optional space — into the clause's end.  The next segment then starts
# cleanly on the first word of real content.
#
# Offset translation
# ------------------
# Pass 1 runs on each Layer-1 segment's text, so sentence start_char/end_char
# are relative to that segment.  Pass 2 runs on each sentence's text in
# isolation, so benepar's span.start_char/end_char are relative to that
# sentence.  To produce offsets into the ORIGINAL full text we add
# sent_base = segment['start'] + sent.start_char to every benepar offset.

CLAUSE_LABELS = {"S", "SBAR", "SINV", "SQ"}

# Characters that count as closing quotation marks for the trailing-bridge
# absorption rule.
_CLOSING_QUOTES_BRIDGE = {'"', "'", "”", "’"}


def _advance_past_trailing_punct(text, pos, end):
    """
    From position `pos` in `text`, step over the punctuation "bridge" that
    typically closes a clause in the source text.

    The bridge has up to three parts (each optional except the comma):
      1. A comma — the standard separator after a subordinate clause.
      2. A closing quotation mark — closes an embedded direct quote.
      3. A single space — separates the bridge from the next clause.

    Only a comma at `pos` triggers absorption.  If `text[pos]` is not a
    comma, the function returns `pos` unchanged.

    Examples
    --------
      "...the 1.5-degree target," says X"   →  pos lands on 's'
      "...the EU objective, the council..."  →  pos lands on 't'
      "...protection schemes."              →  pos unchanged (no comma)
    """
    if pos >= end or text[pos] != ',':
        return pos          # no comma → nothing to absorb
    pos += 1                # step over the comma
    if pos < end and text[pos] in _CLOSING_QUOTES_BRIDGE:
        pos += 1            # step over an immediately following closing quote
    if pos < end and text[pos] == ' ':
        pos += 1            # step over the space that separates the bridge
    return pos


def _direct_embedded_clauses(sent):
    """
    Return clause-labelled spans that are direct children of the sentence root.

    benepar stores every parse-tree node in `sent._.constituents` as a flat
    list of (possibly overlapping) Span objects.  We filter in two steps:

    Step 1 — keep clause-labelled spans strictly smaller than the full sentence
             (the root S node, which spans the whole sentence, is excluded).
    Step 2 — from those, keep only spans NOT enclosed by any other clause span
             in the list.  These are the outermost embedded clauses — the ones
             directly beneath the root — which are the attribution boundaries.
    """
    all_spans = list(sent._.constituents)

    # Step 1
    clausal = [
        span for span in all_spans
        if any(label in CLAUSE_LABELS for label in span._.labels)
        and not (span.start == sent.start and span.end == sent.end)
    ]

    # Step 2  —  "other strictly contains span" means:
    #   other starts at or before span AND ends at or after span,
    #   but is not the identical span.
    direct = [
        span for span in clausal
        if not any(
            other.start <= span.start
            and other.end >= span.end
            and not (other.start == span.start and other.end == span.end)
            for other in clausal
            if other is not span
        )
    ]

    return sorted(direct, key=lambda s: s.start_char)


# Complements of reporting verbs, at any depth (#76)
# -------------------------------------------------
# Only the clauses directly under the root are cut above, so that segments don't multiply.
# But the words that a reporting verb introduces can sit deeper in the tree:
#   The Observer had a story [which was about … and revealed [that the tribe had been known…]]
# Here the "that" clause is cut too: a verb phrase headed by a reporting verb (REPORTING_VERBS,
# below) cuts at the start of the first clause that follows its verb, wherever it sits.

def _reporting_complement_starts(sent):
    """Character offsets, in the sentence, of the clauses that a reporting verb governs."""
    starts = []
    for vp in sent._.constituents:
        if "VP" not in vp._.labels:
            continue
        children = list(vp._.children)
        verb = next((c for c in children if len(c) == 1 and c[0].tag_.startswith("VB")), None)
        if verb is None or verb[0].lemma_.lower() not in REPORTING_VERBS:
            continue
        clause = next((c for c in children if c.start_char > verb.start_char
                       and {"S", "SBAR"} & set(c._.labels)), None)
        if clause is not None:
            starts.append(clause.start_char)
    return starts


def _span(text, base, start, end):
    """The segment dict for text[start:end], whose offsets in the full text start at `base`."""
    return {"text": text[start:end], "start": base + start, "end": base + end}


def extract_clauses(segment, nlp, failures=None, complement_cuts=None):
    """
    Apply the constituency parser to one coarse segment and return fine-grained
    clause-level segments, with offsets back into the original full text.

    Two passes are made:
      1. spaCy alone (benepar disabled) detects sentence boundaries.
      2. benepar is run on each sentence individually to find clause splits.
         Sentences where benepar fails are returned unsplit; any actor
         change within them will be missed downstream.

    `segment` — dict {'text', 'start', 'end'} from Layer 1.
    `nlp`     — spaCy pipeline with benepar added.
    `complement_cuts` — if given, the offsets in the full text where a clause that a
    reporting verb governs starts, at any depth, are added to it, for Layer 3.
    """
    base = segment["start"]

    # Pass 1 — sentence detection without benepar.
    with nlp.select_pipes(disable=["benepar"]):
        spacy_doc = nlp(segment["text"])

    result = []
    cursor = 0

    def extend_last_segment(end):
        """Extend the last segment to `end` (offset in the coarse segment), to cover
        the end of a sentence that benepar did not see, such as trailing whitespace."""
        last = result[-1]
        if last["end"] < base + end:
            last["text"] += segment["text"][last["end"] - base:end]
            last["end"] = base + end

    for sent in spacy_doc.sents:

        # Whitespace between consecutive sentences within this segment.
        if sent.start_char > cursor:
            result.append(_span(segment["text"], base, cursor, sent.start_char))

        sent_text = segment["text"][sent.start_char:sent.end_char]
        sent_base = base + sent.start_char
        # benepar fails on every sentence that ends in whitespace, such as the last
        # sentence of a paragraph, so it parses the sentence without it. The
        # whitespace is added back to the sentence's last segment below.
        parse_text = sent_text.rstrip()

        if not parse_text:
            # A whitespace-only sentence: nothing to parse.
            result.append(_span(sent_text, sent_base, 0, len(sent_text)))
            cursor = sent.end_char
            continue

        # Pass 2 — benepar constituency parse for this sentence.
        try:
            benepar_doc = nlp(parse_text)
            # benepar returns exactly one sentence when given one sentence.
            benepar_sent = next(iter(benepar_doc.sents))
        except (AssertionError, ValueError, StopIteration):
            # benepar fails on some sentences: AssertionError (tokenizer offset
            # mismatch), ValueError (more than 512 sub-word tokens), StopIteration
            # (no sentence returned). Return this sentence unsplit; any actor
            # change inside it will be missed downstream.
            if failures is not None:
                failures.append(_span(sent_text, sent_base, 0, len(sent_text)))
            result.append(_span(sent_text, sent_base, 0, len(sent_text)))
            cursor = sent.end_char
            continue

        embedded = _direct_embedded_clauses(benepar_sent)
        if complement_cuts is not None:
            complement_cuts.extend(sent_base + pos for pos in _reporting_complement_starts(benepar_sent))

        if not embedded:
            # No embedded clause found: the whole sentence is one segment.
            result.append(_span(sent_text, sent_base, benepar_sent.start_char, benepar_sent.end_char))
            extend_last_segment(sent.end_char)
            cursor = sent.end_char
            continue

        # Walk through the direct embedded clauses in order, emitting:
        #   • the text before the first clause (reporting verb, subject, …)
        #   • each clause, extended to absorb its trailing punctuation bridge
        #   • gaps between consecutive clauses (e.g. "and", "but")
        #   • trailing text after the last clause (period, closing quote, …)
        inner = benepar_sent.start_char

        for clause in embedded:
            if clause.start_char > inner:           # text before this clause
                result.append(_span(sent_text, sent_base, inner, clause.start_char))

            clause_end = _advance_past_trailing_punct(
                sent_text, clause.end_char, benepar_sent.end_char
            )

            result.append(_span(sent_text, sent_base, clause.start_char, clause_end))   # the clause itself
            inner = clause_end

        if inner < benepar_sent.end_char:           # trailing punctuation, etc.
            result.append(_span(sent_text, sent_base, inner, benepar_sent.end_char))

        extend_last_segment(sent.end_char)
        cursor = sent.end_char

    # Content after the last sentence within this segment (edge case).
    if cursor < len(segment["text"]):
        result.append(_span(segment["text"], base, cursor, len(segment["text"])))

    return result


# ───────────────────────────────────────────────────────────────────────────────
# LAYER 3  —  Cuts around quotes and cues  (#76)
# ───────────────────────────────────────────────────────────────────────────────
#
# Problem
# -------
# Attribution gives whole segments to a speaker. A segment that holds both a
# speaker's words and the text that introduces them, the cue, can only be given
# whole: the cue then counts as the speaker's words, and extraction reads
# "X said" as something X said. Layer 2 cuts at clauses, which misses the cases
# where the words are a quote or a noun phrase rather than a clause:
#   According to Geezer Butler, "It'll be the first time…"
#   Joyce McMillan called the Fringe "the most amazing barometer…"
#
# Where the words of a speaker start and end
# ------------------------------------------
# When the named-actor-attribution dataset was annotated, a speaker's words started
# and ended at three kinds of places:
#   (a) quotation marks, where a quote explicitly starts and ends;
#   (b) sentence ends, where it implicitly starts or ends: Layer 2 cuts there;
#   (c) just before, or after, a cue: "he said that X", "X, said professor Y".
# This layer adds cuts at (a) and (c), on top of the segments of Layers 0 to 2.
# It only adds cuts: the segments still reconstruct the text exactly.
#
# The cuts
# --------
#   Quotes      — before an opening quotation mark and after its closing one
#                 (with a comma or semicolon right after it), at every top-level
#                 quote. Scare quotes get cut too: a few more segments, which
#                 costs less than missing a short quote.
#   Cues        — around a reporting verb with its subject and modifiers, found in
#                 spaCy's dependency parse: "said Anna Berg, director of the
#                 association, in a statement", "he told reporters", "according
#                 to X". Not around its complement: the clause or quote it
#                 introduces is the speaker's words. For verbs whose object is
#                 what the speaker says ("called the plan a disaster", "defended
#                 it as…"), the cue ends at the verb.
#   Complements — where a clause that a reporting verb governs starts, at any
#                 depth in benepar's tree (found in Layer 2).
#
# Measured against the gold of named-actor-attribution v1.1.0, these cuts, with
# Layer 5, take the text that no attribution of whole segments could get right
# from 2.9% to 0.7% of the speakers' words on the test split, for about a fifth
# more segments (#76).

# The verbs that introduce what someone says, writes or holds.
REPORTING_VERBS = set("""
    say tell add explain argue claim note write state insist warn comment reply respond ask admit
    believe think suggest confirm announce report declare conclude point emphasize emphasise stress
    acknowledge complain agree continue recall predict tweet post blog deny reiterate maintain accuse
    urge assert contend observe remark mention reveal testify quip joke concede caution estimate
    call describe defend dismiss label dub brand term praise criticise criticize condemn hail slam
""".split())
# Verbs whose object is what the speaker says: the cue ends at the verb.
SPEECH_OBJECT_VERBS = set("call describe defend dismiss label dub brand term praise criticise criticize condemn hail slam".split())
# The dependents of a reporting verb that belong to its cue.
_CUE_DEPENDENTS = {"nsubj", "nsubjpass", "aux", "auxpass", "neg", "prt", "prep", "agent", "dative",
                   "npadvmod", "advmod", "dobj", "attr", "appos"}
_SUBJECT_AND_AUXILIARIES = {"nsubj", "nsubjpass", "aux", "auxpass", "neg"}
_QUOTE_MARKS = set('"“”‘’')


def quote_spans(text):
    """The top-level quotations of `text`, as (opening mark, closing mark) offsets.

    Curly double quotes pair by direction. A straight double quote opens after a
    non-alphanumeric character and closes the open one. A curly single quote opens
    after a non-alphanumeric character and closes before one, so that apostrophes
    (don’t) are left alone. A blank line closes whatever is open."""
    spans = []
    double = single = straight = None
    for i, ch in enumerate(text):
        prev = text[i - 1] if i else " "
        nxt = text[i + 1] if i + 1 < len(text) else " "
        if ch == "\n" and nxt == "\n":
            double = single = straight = None
        elif ch == "“":
            if double is None:
                double = i
        elif ch == "”":
            if double is not None:
                spans.append((double, i))
                double = None
        elif ch == '"':
            if straight is None and not prev.isalnum():
                straight = i
            elif straight is not None:
                spans.append((straight, i))
                straight = None
        elif ch == "‘" and not prev.isalnum():
            if single is None and double is None and straight is None:
                single = i
        elif ch == "’" and not nxt.isalnum():
            if single is not None:
                spans.append((single, i))
                single = None
    return sorted(spans)


def _after_closing_punctuation(text, pos):
    """Step over a comma or semicolon, then spaces, that close a quote or a cue."""
    while pos < len(text) and text[pos] in ",;":
        pos += 1
    while pos < len(text) and text[pos] in " \t":
        pos += 1
    return pos


def quote_cuts(text):
    """Cut points before each top-level quote and after it."""
    cuts = set()
    for opening, closing in quote_spans(text):
        cuts.add(opening)
        cuts.add(_after_closing_punctuation(text, closing + 1))
    return cuts


def cue_spans(doc):
    """The reporting cues of a spaCy doc, as (start, end) character offsets: a reporting
    verb with its subject and modifiers, without the clause or quote it introduces."""
    spans = []
    for verb in doc:
        lemma = verb.lemma_.lower()
        if lemma == "accord" and verb.lower_ == "according":
            tokens = list(verb.subtree)
        elif (lemma in REPORTING_VERBS and verb.pos_ in ("VERB", "AUX")
              and any(c.dep_ in ("nsubj", "nsubjpass") for c in verb.children)):
            tokens = [verb]
            for child in verb.children:
                if lemma in SPEECH_OBJECT_VERBS and child.dep_ not in _SUBJECT_AND_AUXILIARIES:
                    continue
                if child.dep_ not in _CUE_DEPENDENTS:
                    continue
                subtree = list(child.subtree)
                if child.dep_ == "dobj" and (child.pos_ not in ("NOUN", "PROPN", "PRON")
                                             or any(t.text in _QUOTE_MARKS for t in subtree)):
                    continue   # an object that is what the speaker says
                tokens += subtree
        else:
            continue
        ids = {t.i for t in tokens}
        first, last = min(ids), max(ids)
        # Punctuation between two of the cue's tokens is part of it: "said X, director of Y, in a statement".
        ids |= {k for k in range(first, last + 1) if doc[k].is_punct and doc[k].text not in _QUOTE_MARKS}
        ids = sorted(ids)
        # Keep the unbroken run of tokens around the verb.
        at = ids.index(verb.i)
        lo = hi = at
        while lo > 0 and ids[lo - 1] == ids[lo] - 1:
            lo -= 1
        while hi < len(ids) - 1 and ids[hi + 1] == ids[hi] + 1:
            hi += 1
        span = doc[ids[lo]:ids[hi] + 1]
        if any(t.text in _QUOTE_MARKS for t in span):
            continue
        spans.append((span.start_char, span.end_char))
    return spans


def cue_cuts(text, doc):
    """Cut points before each reporting cue and after it."""
    cuts = set()
    for start, end in cue_spans(doc):
        cuts.add(start)
        cuts.add(_after_closing_punctuation(text, end))
    return cuts


def apply_cuts(segments, text, cuts):
    """Split the segments at the cut points that fall inside them."""
    result = []
    for seg in segments:
        inner = sorted(p for p in cuts if seg["start"] < p < seg["end"])
        bounds = [seg["start"]] + inner + [seg["end"]]
        for start, end in zip(bounds, bounds[1:]):
            result.append({"text": text[start:end], "start": start, "end": end})
    return result


# ───────────────────────────────────────────────────────────────────────────────
# LAYER 4  —  Micro-segment merging
# ───────────────────────────────────────────────────────────────────────────────
#
# Problem
# -------
# Layer 2 sometimes isolates very short fragments — a lone space, a period,
# a closing quotation mark, a ", " pair — that carry no independent attribution
# meaning.  These are better absorbed into a neighbouring segment.
#
# Definition
# ----------
# A "micro-segment" is any segment whose text is 2 characters or shorter.
#
# Merge direction
# ---------------
# The default is to absorb a micro into the PREVIOUS segment, because most
# micro-fragments are tail punctuation (a period or closing quote that ends
# the preceding content).
#
# The one exception is an OPENING quotation mark: it starts a new quoted
# voice and semantically belongs to the quoted content that follows it, so
# it should be prepended to the NEXT segment instead.
#
# Distinguishing opening from closing quotation marks
# ----------------------------------------------------
# Unicode "curly" quotes are directional — unambiguous:
#   Opening:  " (U+201C)  ' (U+2018)
#   Closing:  " (U+201D)  ' (U+2019)
#
# ASCII straight quotes (" and ') are ambiguous.  Heuristic: look at the
# character immediately before the micro in the original text.  If that
# character is a letter or sentence-ending punctuation (.!?), the quote is
# almost certainly closing (it ends the content that just finished).
# Otherwise it is treated as opening.
#
# Algorithm — two passes on the pre-marked micro list
# ----------------------------------------------------
# All micro-segments are identified BEFORE any merging begins.  This matters
# when two micros sit next to each other: each gets its direction decided
# independently, rather than the second one seeing an already-grown first
# neighbour and incorrectly staying put.
#
#   Pass 1  (left → right):  opening-quote micros are prepended to the next
#           segment (accumulated as a "pending prefix" until a non-opening-
#           quote segment is reached).
#
#   Pass 2  (left → right):  all remaining micros are appended to the
#           previous segment.
#
# Edge cases
# ----------
# • Opening-quote micro at the END of the list — no next segment exists.
#   Fall back: attach to the previous segment instead.
# • Any micro at the START of the list after Pass 2 — no previous exists.
#   Fall back: prepend to the next segment.

_OPEN_QUOTES  = {'“', '‘'}   # " and ' (Unicode opening curly quotes)
_CLOSE_QUOTES = {'”', '’'}   # " and ' (Unicode closing curly quotes)


def _is_opening_quote_micro(seg, original_text):
    """
    Return True if this micro-segment is an OPENING quotation mark that
    should be glued to the next segment rather than the previous one.
    """
    text = seg["text"]
    has_open  = any(ch in _OPEN_QUOTES  for ch in text)
    has_close = any(ch in _CLOSE_QUOTES for ch in text)

    # Unicode directional quotes: unambiguous.
    if has_open and not has_close:
        return True
    if has_close:
        return False   # closing quote (possibly mixed with a period, e.g. '."')

    # ASCII straight quotes only: use context from the original text.
    if any(ch in ('"', "'") for ch in text):
        pos = seg["start"]
        # A closing quote follows a word character or sentence-ending punctuation.
        if pos > 0 and (original_text[pos - 1].isalpha() or original_text[pos - 1] in ".!?"):
            return False   # likely closing → glue to previous
        return True        # likely opening → glue to next

    return False           # not a quote at all → glue to previous (Pass 2)


def merge_microsegments(segments, original_text):
    """
    Absorb micro-segments (text length ≤ 2) into their neighbours.

    Pass 1: opening-quote micros are prepended to the following segment.
    Pass 2: all remaining micros are appended to the preceding segment.

    The lossless guarantee is maintained: each merged segment's text is a
    simple concatenation, and its start/end span the full merged range.
    """
    # ── Pass 1: opening-quote micros → glue to next ───────────────────────────────────────
    # We walk left to right, accumulating opening-quote micros in `pending`.
    # As soon as we reach a segment that is NOT an opening-quote micro, we
    # flush the pending list by prepending it to that segment.
    pass1   = []
    pending = []   # opening-quote micros not yet attached to a host segment

    for seg in segments:
        if len(seg["text"]) <= 2 and _is_opening_quote_micro(seg, original_text):
            pending.append(seg)
        else:
            if pending:
                all_segs = pending + [seg]
                pass1.append({
                    "text":  "".join(s["text"] for s in all_segs),
                    "start": all_segs[0]["start"],
                    "end":   all_segs[-1]["end"],
                })
                pending = []
            else:
                pass1.append(seg)

    # Fallback: opening-quote micro(s) at the very end of the list (no next
    # segment exists).  Attach them to the last result segment instead.
    if pending:
        extra = "".join(s["text"] for s in pending)
        if pass1:
            prev = pass1[-1]
            pass1[-1] = {
                "text":  prev["text"] + extra,
                "start": prev["start"],
                "end":   pending[-1]["end"],
            }
        else:
            # Degenerate: the entire input consisted of opening-quote micros.
            pass1.append({
                "text":  extra,
                "start": pending[0]["start"],
                "end":   pending[-1]["end"],
            })

    # ── Pass 2: remaining micros → glue to previous ──────────────────────────────────────
    # Walk left to right.  When a micro is encountered and there is already a
    # segment in the result, merge it into that last segment.
    pass2 = []
    for seg in pass1:
        if len(seg["text"]) <= 2 and pass2:
            prev = pass2[-1]
            pass2[-1] = {
                "text":  prev["text"] + seg["text"],
                "start": prev["start"],
                "end":   seg["end"],
            }
        else:
            pass2.append(seg)

    # Fallback: the very first segment is still micro after Pass 2 (there was
    # no previous to absorb it).  Prepend it to the next segment.
    if len(pass2) >= 2 and len(pass2[0]["text"]) <= 2:
        merged_text = pass2[0]["text"] + pass2[1]["text"]
        pass2 = [{
            "text":  merged_text,
            "start": pass2[0]["start"],
            "end":   pass2[1]["end"],
        }] + pass2[2:]

    return pass2


# ───────────────────────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ───────────────────────────────────────────────────────────────────────────────


# ───────────────────────────────────────────────────────────────────────────────
# LAYER 5  —  A leading "that" goes with the cue  (#76)
# ───────────────────────────────────────────────────────────────────────────────
#
# Layers 2 and 3 cut at the start of a clause, its "that" included:
#   "and revealed | that the tribe had been known…"
# The dataset's gold leaves "that" out of the speaker's words, and it reads as part
# of the cue. So a lowercase "that" that opens a segment moves, with the space after
# it, to the end of the segment before, when spaCy reads it as the complementizer
# of a clause (`mark`). A determiner stays: "That decision was wrong", "that deal".

_LEADING_THAT_RE = re.compile(r"that\s+")


def move_leading_that(segments, text, doc):
    """Move a segment's leading complementizer "that" to the end of the previous segment."""
    marks = {t.idx for t in doc if t.text == "that" and t.dep_ == "mark"}
    result = [dict(seg) for seg in segments]
    for prev, seg in zip(result, result[1:]):
        m = _LEADING_THAT_RE.match(seg["text"])
        if m and seg["start"] in marks and m.end() < len(seg["text"]):
            prev["end"] = seg["start"] = seg["start"] + m.end()
    return [{"text": text[seg["start"]:seg["end"]], "start": seg["start"], "end": seg["end"]} for seg in result]

def segment_text(text, nlp, failures=None, stats=None):
    """
    Run the segmentation layers and return fine-grained segment dicts.

    Each returned dict has: {'id': int, 'text': str, 'start': int, 'end': int}
    Sentences benepar could not parse, which stay unsplit, are added to `failures`.
    If `stats` is a dict, the number of cuts that Layers 3 and 5 make is added to it,
    for the report.

    Guarantee: ''.join(seg['text'] for seg in result) == text
    """
    forced = find_forced_boundaries(text)          # Layer 0
    coarse = discourse_split(text, forced)         # Layer 1
    log.debug("Layer 0: forced boundaries at %s", forced)
    log.debug("Layer 1: %d coarse segment(s)", len(coarse))
    fine, complements = [], []
    benepar_failures = failures if failures is not None else []
    for seg in coarse:
        fine.extend(extract_clauses(seg, nlp, failures=benepar_failures, complement_cuts=complements))  # Layer 2
    for f in benepar_failures:
        log.debug("benepar failed on characters %d–%d, left unsplit: %r", f["start"], f["end"], f["text"])

    with nlp.select_pipes(disable=["benepar"]):
        doc = nlp(text)                            # dependency parse, for Layers 3 and 5
    existing = {seg["start"] for seg in fine}
    kinds = {"quotes": quote_cuts(text), "cues": cue_cuts(text, doc), "complements": set(complements)}
    cuts = set().union(*kinds.values())
    cut = apply_cuts(fine, text, cuts)             # Layer 3
    raw = merge_microsegments(cut, text)           # Layer 4
    moved = move_leading_that(raw, text, doc)      # Layer 5
    if stats is not None:
        made = {seg["start"] for seg in raw} - existing
        for kind, points in kinds.items():
            stats[kind] = stats.get(kind, 0) + len(made & points)
        stats["that_moved"] = stats.get("that_moved", 0) + sum(a["start"] != b["start"] for a, b in zip(raw, moved))
        stats["segments_before"] = stats.get("segments_before", 0) + len(merge_microsegments(fine, text))
    log.debug("Layer 3: %d cut(s) added around quotes, cues and complements", len({s["start"] for s in raw} - existing))
    return [
        {"id": i, "text": seg["text"], "start": seg["start"], "end": seg["end"]}
        for i, seg in enumerate(moved)
    ]


def step_1_segment(text, nlp):
    """
    Segment the text and return (segments, html_content).

    segments     — list of dicts: {'id': int, 'text': str, 'start': int, 'end': int}
    html_content — monitoring HTML string for the report
    """
    stats = {}
    segments = segment_text(text, nlp, stats=stats)
    html_content = segmentation_monitoring_html(segments, stats)
    return segments, html_content


def segmentation_monitoring_html(segments: list, stats: dict | None = None) -> str:
    method_description = (
        "The text is split into fine-grained segments, so that each one can be given to a single actor: "
        "attribution gives whole segments, so a segment that mixes a speaker's words with other text "
        "can't be attributed right. Every layer only adds cuts: the segments reconstruct the text exactly."
        "<ul><li><b>Layer 0</b> detects section headings that were merged into body prose during HTML scraping "
        "and forces a boundary before the following sentence. </li>"
        "<li><b>Layer 1</b> splits at discourse-level boundaries: colons that introduce direct quotations "
        "(e.g. <i>X said: “…”</i>). </li>"
        "<li><b>Layer 2</b> applies a two-pass strategy per coarse segment: first spaCy’s dependency "
        "parser (without benepar) detects sentence boundaries; then benepar runs on each sentence "
        "individually to split further at syntactic clause boundaries—the S, SBAR, SINV, and SQ nodes "
        "directly beneath the sentence root—which mark where the attributed actor can change "
        "mid-sentence. Deeper in the tree, only the clause that a reporting verb governs is cut "
        "(<i>…and revealed | that the tribe had been known…</i>). Sentences benepar fails on stay unsplit.</li>"
        "<li><b>Layer 3</b> cuts where a speaker's words start and end, as found when annotating the "
        "named-actor-attribution dataset (#76): at quotation marks, before an opening quote and after its "
        "closing one; around cues, a reporting verb with its subject and modifiers "
        "(<i>“…,” | said Anna Berg, director of the association, in a statement.</i>, "
        "<i>According to X, | “…”</i>), found in spaCy’s dependency parse, while the clause or quote it "
        "introduces stays with the speaker; and at the clauses of Layer 2’s reporting verbs. "
        "Sentence ends, the other place where words start and end, are already cut. "
        "Scare quotes are cut too, which costs a few segments.</li>"
        "<li><b>Layer 4</b> absorbs any stray micro-fragments (≤2 chars, e.g. lone commas or quotes) "
        "into their neighbours. </li>"
        "<li><b>Layer 5</b> moves a segment’s leading <i>that</i>, when spaCy reads it as the complementizer "
        "of a clause, to the end of the segment before: it goes with the cue "
        "(<i>he said that | the plan…</i>), as in the dataset’s gold.</li>"
        "</ul>"
        "Measured on the gold of named-actor-attribution v1.1.0 (test split, in aggregate), Layers 3 and 5 "
        "bring the speakers' words that no attribution of whole segments could get right from 2.9% to 0.7%, "
        "for about a fifth more segments."
    )
    if stats:
        added = stats.get("quotes", 0) + stats.get("cues", 0) + stats.get("complements", 0)
        method_description += (
            f"<p>In this text: {len(segments)} segments, {stats.get('segments_before', len(segments))} without "
            f"Layers 3 and 5. Layer 3 made {added} cut{'s' if added != 1 else ''}: "
            f"{stats.get('quotes', 0)} at quotes, {stats.get('cues', 0)} around cues and "
            f"{stats.get('complements', 0)} at complement clauses (a cut can be of more than one kind). "
            f"Layer 5 moved {stats.get('that_moved', 0)} <i>that</i>.</p>")
    content = "".join(
        f'<mark class="seg{seg["id"] % 2}">{html_lib.escape(seg["text"])}</mark>'
        for seg in segments
    )
    return f"<article><h3>Method</h3>{method_description}</article><p>{content}</p>"
