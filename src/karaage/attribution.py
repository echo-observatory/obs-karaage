from __future__ import annotations
import itertools
import logging
import re
import html as html_lib
from pydantic import BaseModel, ConfigDict, Field, model_validator
from karaage import llm

log = logging.getLogger(__name__)


# What the model sees calls actors "sources": the system prompt, and the answer format with
# its "main" and "other" names (the user prompt also says "speakers"). This wording is kept
# on purpose: "source" covers organisations and documents, where "speaker" suggests a person.
# The aliases read the answer into the names used everywhere else, those of the output
# (docs/design-1.1.0.md, section 2).
#
# The answer gives each actor's ranges as "passages", each with its cue: the segment that
# names the source or signals their words, such as "she said". Asking for the cue first leads
# the model to leave it out of the range (#53), but it often includes it anyway. So the code
# takes each passage's cue out of its range, splitting the range when the cue is inside it,
# unless the range is the cue alone: the cue and the words then share a segment (#79). An
# actor keeps the passages' cues only to keep range resolution from joining two of its ranges
# across one of them (#76).

class Actor(BaseModel):
    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)
    canonical_name: str = Field(alias="main")
    aliases: list[str] = Field(alias="other")
    descriptions: list[str] = Field(default_factory=list)   # roles, titles, affiliations: not names (#103)
    kind: str | None = None    # one of ACTOR_KINDS
    segments: list[list[int]]  # list of [start, end] inclusive ranges
    cues: list[int] = Field(default_factory=list, exclude=True)   # the passages' cue segments, not output

    @model_validator(mode="before")
    @classmethod
    def read_passages(cls, data):
        """Read the answer's passages into the actor's ranges and cues."""
        if isinstance(data, dict) and "passages" in data:
            passages = [p for p in data.pop("passages") if isinstance(p, dict)]
            data = {**data, "segments": [r for p in passages if "segments" in p
                                         for r in without_cue(p["segments"], cue_of(p))],
                    "cues": [cue for p in passages if (cue := cue_of(p)) is not None]}
        return data


def cue_of(passage: dict) -> int | None:
    """The passage's cue segment, if the answer gives one."""
    cue = passage.get("cue")
    return cue if isinstance(cue, int) and not isinstance(cue, bool) else None


def without_cue(r, cue: int | None) -> list:
    """A passage's range without its cue's segment (#79): one, two or no ranges.

    A range that is the cue alone stays whole, and so does anything that isn't a list of
    integers: normalize_answer reads it as before.
    """
    if cue is None or not isinstance(r, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in r):
        return [r]
    if len(r) == 2 and r[0] <= r[1]:
        start, end = r
        if start == end or not start <= cue <= end:
            return [r]
        return [part for part in ([start, cue - 1], [cue + 1, end]) if part[0] <= part[1]]
    if len(r) != 2 and cue in r and len(set(r)) > 1:   # a list of single segments
        return [[i, i] for i in r if i != cue]
    return [r]


class AttributionResult(BaseModel):
    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)
    actors: list[Actor] = Field(alias="sources")


# Step-level configuration
RESERVED_TOKENS_ATTRIBUTION = 2_500   # prompt framing + expected output
# Every list in the answer has a maximum, so that a model caught in a repetition loop
# has to close it. Loops seen on the test dataset: an alias list ("we", "I", "we", ...)
# and the list of actors itself. The largest legitimate lists seen are 28 actors,
# 26 ranges for one actor and 10 aliases.
MAX_ACTORS = 40
MAX_RANGES = 40
MAX_ALIASES = 10
# The outputs keep "person" and "organisation" (the snapshot specification's kinds) and
# give null for the others (docs/design-1.1.0.md, section 3.4).
ACTOR_KINDS = ["person", "organisation", "document", "unknown"]

SYSTEM_PROMPT_ATTRIBUTION = """\
You analyze a text to identify who said or wrote what. A source is a person, an organization, or a document whose words the text reports, quoted or paraphrased.

The text is divided into numbered segments. For each source, you list the passages containing what they said, each with its cue.

For each passage, first give its cue: the segment where the text signals that the source said or wrote these words, such as "X said", "according to Y" or "Z noted". Text that only describes what someone does, makes or is (a show, a video, a decision, a role) is not their words: it belongs to the text's author, even when it names them. A passage runs as long as the source's words continue, over several sentences if need be, even where they are not signalled again. Then give the segments that hold the source's own words: they do not include the cue's segment, unless the cue and the words share one segment.

Example: in `[5] The deal will close by March, [6] she confirmed.` — the cue is segment 6, and the passage's segments are [5, 5].

For each source, provide:
- "main": canonical name: the full name of a person, the official name of an organization, or the title of a document, as far as the text gives it
- "other": list of the other names the text uses for the source, such as other spellings, short forms, a surname used alone, or an acronym (may be empty)
- "descriptions": list of the descriptions the text gives the source, such as roles, titles and affiliations, as the text gives them: "the minister", "security expert", "a spokesperson for the company" (may be empty)
- "kind": "person" or "organisation" for a source the text names; "document" for a document; "unknown" for a source the text does not name but only describes, such as "officials", "a man" or "researchers", with the description as its "main" name
- "passages": list of passages, each with:
  - "cue": the ID of the segment holding the passage's cue, or null when the text gives none
  - "segments": the [start, end] inclusive segment ID range containing what the source said

Rules:
- Do not include the base author/narrator.
- "other" lists names only: a description goes in "descriptions". Neither lists pronouns such as "I", "we", "she", "they" or "our".
- Prefer a human as the source when one is named. When no human is named but a document, study, or report is identified, use that as the "main" name.
- Ranges are inclusive: [3, 5] covers segments 3, 4, and 5. A single segment is [n, n].
- If a source's statements appear in non-contiguous parts, list each contiguous block as a separate passage.
"""


ATTRIBUTION_SCHEMA = {
    "type": "object",
    "title": "AttributionResult",
    "properties": {
        "sources": {
            "type": "array",
            "maxItems": MAX_ACTORS,
            "items": {
                "type": "object",
                "properties": {
                    "main": {"type": "string"},
                    "other": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_ALIASES},
                    "descriptions": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_ALIASES},
                    "kind": {"type": "string", "enum": ACTOR_KINDS},
                    "passages": {
                        "type": "array",
                        "maxItems": MAX_RANGES,
                        "items": {
                            "type": "object",
                            "properties": {   # the cue first, so that the model gives it before the range
                                "cue": {"type": ["integer", "null"]},
                                "segments": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                            },
                            "required": ["cue", "segments"],
                        },
                    },
                },
                "required": ["main", "other", "descriptions", "kind", "passages"],
            },
        }
    },
    "required": ["sources"],
}


def estimate_tokens(text: str) -> int:
    # ~4 characters per token for English (conservative)
    return len(text) // 4


def format_segments_range(segments: list, start: int, end: int) -> str:
    return "\n".join(
        f"[{seg['id']}] {seg['text']}"
        for seg in segments
        if start <= seg["id"] <= end
    )


def build_prompt(formatted_segments: str) -> str:
    return (
        "Read the text below and identify all speakers with their segment ranges. "
        "Each segment is labelled [ID].\n\n"
        f"{formatted_segments}"
    )


def find_split(segments: list, start: int, end: int) -> int:
    """Return a segment ID near the middle of [start, end] that ends a sentence.

    The ID is never `end`, so that both halves, [start, mid] and [mid + 1, end], hold
    segments: splitting at `end` would send the same range again, endlessly.
    """
    ids = [seg["id"] for seg in segments if start <= seg["id"] <= end]
    mid_pos = len(ids) // 2
    sentence_enders = ('.', '!', '?', '."', '!"', '?"')
    search_radius = max(1, len(ids) // 4)

    for offset in range(0, search_radius + 1):
        for delta in ([0] if offset == 0 else [offset, -offset]):
            idx = mid_pos + delta
            if 0 <= idx < len(ids) - 1:
                candidate = ids[idx]
                text = segments[candidate]["text"].strip()
                if any(text.endswith(e) for e in sentence_enders):
                    return candidate
    return ids[min(mid_pos, len(ids) - 2)]  # fallback: the middle regardless of punctuation, never `end`


def merge_actors(actors: list[Actor]) -> list[Actor]:
    """Combine the actors with the same canonical name, in the order they first appear."""
    by_name: dict[str, Actor] = {}
    for actor in actors:
        if actor.canonical_name in by_name:
            existing = by_name[actor.canonical_name]
            by_name[actor.canonical_name] = Actor(
                canonical_name=actor.canonical_name,
                aliases=list(dict.fromkeys(existing.aliases + actor.aliases)),   # keeps the order, unlike a set
                descriptions=list(dict.fromkeys(existing.descriptions + actor.descriptions)),
                kind=existing.kind or actor.kind,
                segments=existing.segments + actor.segments,
                cues=existing.cues + actor.cues,
            )
        else:
            by_name[actor.canonical_name] = actor
    return list(by_name.values())


def merge_results(left: AttributionResult, right: AttributionResult) -> AttributionResult:
    """Merge the attributions of two parts of the text, combining actors with the same canonical name."""
    return AttributionResult(actors=merge_actors(left.actors + right.actors))


def split_may_help(error: Exception) -> bool:
    """Whether attributing a smaller part of the text may avoid `error`: an answer that is
    cut off, empty or not valid JSON, or a request the backend refuses as invalid (HTTP 400),
    such as a prompt longer than the context. Other errors (403, 429, connection) are not
    about the size of the request."""
    return llm.answer_of(error) is not None or llm.is_bad_request(error)


# How many times a part of the text is split again after an unusable answer, at most:
# a model that fails at every size, such as one caught in a loop, then costs at most
# 15 calls, instead of about two per segment. Halving once was enough in the evals (#48).
MAX_SPLIT_DEPTH = 3


def run_attribution(segments: list, start: int, end: int,
                    splits: list | None = None, depth: int = 0) -> AttributionResult:
    """Attribute segments [start, end], splitting them in two when the prompt is estimated
    not to fit the active profile's context, or when the answer can't be used (`split_may_help`),
    up to MAX_SPLIT_DEPTH times. Every split is added to `splits`, for the output and the report:
    its reason (`context` or `unusable-answer`), the part it cut, the last segment of the first
    half, and the error after an unusable answer. `depth` counts the latter on the way to this part."""
    if splits is None:
        splits = []
    max_context_tokens = llm.context_tokens()
    formatted = format_segments_range(segments, start, end)
    prompt = build_prompt(formatted)
    estimated = estimate_tokens(SYSTEM_PROMPT_ATTRIBUTION + prompt) + RESERVED_TOKENS_ATTRIBUTION

    def attribute_halves(mid, depth):
        left = run_attribution(segments, start, mid, splits, depth)
        right = run_attribution(segments, mid + 1, end, splits, depth)
        return merge_results(left, right)

    if estimated > max_context_tokens and end > start + 1:
        mid = find_split(segments, start, end)
        log.debug("Segments [%d–%d]: ~%s tokens estimated, over the context of %s: splitting at segment %d",
                  start, end, f"{estimated:,}", f"{max_context_tokens:,}", mid)
        splits.append({"reason": "context", "start": start, "end": end, "mid": mid, "error": None})
        return attribute_halves(mid, depth)

    log.debug("Segments [%d–%d]: ~%s tokens estimated, attributed in one call", start, end, f"{estimated:,}")

    # Cap the answer at what fits in the context: with no limit, a model caught in a
    # repetition loop keeps generating until the request times out.
    max_tokens = max(RESERVED_TOKENS_ATTRIBUTION,
                     max_context_tokens - estimate_tokens(SYSTEM_PROMPT_ATTRIBUTION + prompt))
    try:
        answer = llm.complete_json(SYSTEM_PROMPT_ATTRIBUTION, prompt, ATTRIBUTION_SCHEMA,
                                   name="AttributionResult", strict=False, max_tokens=max_tokens,
                                   parse=AttributionResult.model_validate_json)
    except Exception as e:
        # The answer grows with the text: half the text gives an answer about half as long (#48).
        if end <= start or depth >= MAX_SPLIT_DEPTH or not split_may_help(e):
            raise
        mid = find_split(segments, start, end)
        message = f"{type(e).__name__}: {e}".splitlines()[0]
        print(f"  ⚠️  Attribution of segments [{start}–{end}] failed ({message}); splitting at segment {mid}.")
        splits.append({"reason": "unusable-answer", "start": start, "end": end, "mid": mid, "error": message})
        return attribute_halves(mid, depth + 1)
    return normalize_answer(answer)


def normalize_answer(result: AttributionResult) -> AttributionResult:
    """Repair what a looping model, or a backend that ignores the schema, may return.

    Every range becomes a [start, end] pair: [n] becomes [n, n], [] is dropped, and a
    longer list is read as a list of single segments. A leading "The" leaves the canonical
    name. An actor listed several times is merged into one, and repeated aliases are kept once.
    """
    actors = []
    for actor in result.actors:
        ranges = []
        for r in actor.segments:
            if len(r) == 2:
                ranges.append(list(r))
            elif len(r) == 1:
                ranges.append([r[0], r[0]])
            elif len(r) > 2:
                ranges.extend([i, i] for i in r)
        actors.append(Actor(canonical_name=without_leading_the(actor.canonical_name, actor.kind),
                            aliases=list(dict.fromkeys(actor.aliases)),
                            descriptions=list(dict.fromkeys(actor.descriptions)), kind=actor.kind, segments=ranges,
                            cues=actor.cues))
    return AttributionResult(actors=merge_actors(actors))


def without_leading_the(name: str, kind: str | None) -> str:
    """The canonical name without a leading article "The", except for a person.

    So that "The Observer" and "Observer" are one name, here and across documents (#54). The
    prompt can't ask for it: wording about names moved the ranges and left the names as they were.
    "The" must be a word of its own: "Therapists United" is kept.
    """
    if kind == "person":
        return name
    return re.sub(r"^the\s+(?=\S)", "", name, flags=re.IGNORECASE)


def format_ranges(result: AttributionResult) -> str:
    """The actors' ranges, one actor per line, for the debug log."""
    return "".join(f"\n  {actor.canonical_name} ({actor.kind}): "
                   + (", ".join(f"[{s}, {e}]" for s, e in actor.segments) or "no ranges")
                   for actor in result.actors) or "\n  no actors"


# ============================================================
# resolve_actor_ranges
# ============================================================
# Cleans up the raw LLM output by resolving overlapping and
# near-adjacent ranges in four stages:
#
#   1. Same-actor cleanup   — merge overlapping ranges and merge
#      ranges whose gap (in characters) is below merge_gap_threshold.
#   2. Partial-overlap fix   — for any two ranges from *different*
#      actors that partially overlap (neither contains the other),
#      choose the edit that drops the fewest characters, leaving the
#      pair either disjoint or properly nested.
#   3. Nesting resolution    — when a range from one actor fully
#      contains a range from another, drop the outer (larger) range.
#      Tie-break by actor index (lower index wins).
#   4. Validation            — assert that no cross-actor overlaps
#      survive stages 1-3.

def resolve_actor_ranges(
    result: AttributionResult,
    segments: list,
    merge_gap_threshold: int = 100,
) -> AttributionResult:
    """
    Parameters
    ----------
    result               : AttributionResult read from the model's answer.
    segments             : List of segment dicts with keys 'id', 'text', 'start', 'end'.
    merge_gap_threshold  : Same-actor ranges whose intervening gap is
                           strictly less than this many characters are merged.

    Returns
    -------
    A new AttributionResult with cleaned-up, non-overlapping ranges.
    """

    # ------------------------------------------------------------------
    # Precompute per-segment character counts for fast range summation.
    # ------------------------------------------------------------------
    seg_lengths: dict[int, int] = {seg["id"]: len(seg["text"]) for seg in segments}

    def char_len(start: int, end: int) -> int:
        """Total characters in all segments [start, end] inclusive."""
        return sum(seg_lengths.get(i, 0) for i in range(start, end + 1))

    # ------------------------------------------------------------------
    # Working copy: actor index -> list of mutable [start, end] pairs.
    # We never mutate the original AttributionResult.
    # ------------------------------------------------------------------
    actor_ranges: dict[int, list[list[int]]] = {
        i: [list(r) for r in actor.segments]
        for i, actor in enumerate(result.actors)
    }

    # ==================================================================
    # STAGE 1 — Same-actor merge
    # ==================================================================
    # Two ranges of the same actor are merged when they overlap,
    # are adjacent (gap of 0 segments), or the character count of the
    # gap between them is strictly less than merge_gap_threshold,
    # unless the gap holds one of the actor's cues: in `"…" said X. "…"`,
    # the cue between the two parts of the quote stays out (#76).

    def merge_same_actor(ranges: list[list[int]], cues: set[int]) -> list[list[int]]:
        if not ranges:
            return []
        # Work left-to-right on a sorted copy.
        ordered = sorted(ranges, key=lambda r: r[0])
        merged: list[list[int]] = [ordered[0][:]]

        for cur in ordered[1:]:
            prev = merged[-1]
            # cur[0] <= prev[1]+1 covers both overlapping and directly adjacent.
            if cur[0] <= prev[1] + 1:
                prev[1] = max(prev[1], cur[1])
                continue
            # There is a real gap; check its character length.
            # The gap spans segments (prev[1]+1) through (cur[0]-1).
            gap_chars = char_len(prev[1] + 1, cur[0] - 1)
            gap_has_cue = any(prev[1] < c < cur[0] for c in cues)
            if gap_chars < merge_gap_threshold and not gap_has_cue:
                prev[1] = max(prev[1], cur[1])
            else:
                merged.append(cur[:])

        return merged

    for i in actor_ranges:
        actor_ranges[i] = merge_same_actor(actor_ranges[i], set(result.actors[i].cues))

    # ==================================================================
    # STAGE 2 — Cross-actor partial-overlap resolution
    # ==================================================================
    # A *partial* overlap between R1=[a,b] and R2=[c,d] (different
    # actors) is the case where one range starts first and ends inside
    # the other:
    #   a < c ≤ b < d   (R1 starts first)
    # or symmetrically c < a ≤ d < b.
    #
    # Label the three disjoint sub-ranges:
    #   L = [a, c-1]   — left part, in R1 only
    #   O = [c, b]     — overlap,   in both
    #   R = [b+1, d]   — right part, in R2 only
    #
    # Four one-shot edits resolve the partial overlap by omitting
    # exactly one contiguous piece:
    #   opt1 — drop L from R1 → R1 becomes [c,b]    → R1 nested inside R2
    #   opt2 — drop O from R1 → R1 becomes [a,c-1]  → disjoint
    #   opt3 — drop O from R2 → R2 becomes [b+1,d]  → disjoint
    #   opt4 — drop R from R2 → R2 becomes [c,b]    → R2 nested inside R1
    #
    # Selection criterion (sort key, ascending):
    #   1. Fewest characters dropped.
    #   2. Prefer disjoint over nested (is_nested = 0 < 1).
    #   3. Prefer trimming R2 over R1 (prefers_trim_r1 = 0 < 1).

    def resolve_one_partial_overlap(
        r1: list[int], r2: list[int]
    ) -> tuple[list[int], list[int]]:
        """
        Precondition: r1[0] < r2[0] ≤ r1[1] < r2[1]  (r1 starts first).
        Returns (new_r1, new_r2) after applying the best edit.
        """
        a, b = r1
        c, d = r2

        len_L = char_len(a, c - 1)   # chars removed by opt1
        len_O = char_len(c, b)        # chars removed by opt2 or opt3
        len_R = char_len(b + 1, d)   # chars removed by opt4

        # Each tuple: (dropped_chars, is_nested, prefers_trim_r1, new_r1, new_r2)
        options = [
            (len_L, 1, 1, [c, b],     list(r2)      ),  # opt1: drop L
            (len_O, 0, 1, [a, c - 1], list(r2)      ),  # opt2: drop O from R1
            (len_O, 0, 0, list(r1),   [b + 1, d]    ),  # opt3: drop O from R2
            (len_R, 1, 0, list(r1),   [c, b]        ),  # opt4: drop R
        ]
        options.sort(key=lambda o: (o[0], o[1], o[2]))
        _, _, _, new_r1, new_r2 = options[0]
        return new_r1, new_r2

    def find_partial_overlap():
        """The first partial overlap between two actors' ranges, scanning actor pairs
        (i, j) with i < j, then i's ranges, then j's: (i, ri, j, rj), or None."""
        for i, j in itertools.combinations(actor_ranges, 2):
            for ri, (a, b) in enumerate(actor_ranges[i]):
                for rj, (c, d) in enumerate(actor_ranges[j]):
                    if a < c <= b < d or c < a <= d < b:
                        return i, ri, j, rj
        return None

    MAX_ITERS = 10_000
    for _it in range(MAX_ITERS):
        found = find_partial_overlap()
        if found is None:
            break
        i, ri, j, rj = found
        r1, r2 = actor_ranges[i][ri], actor_ranges[j][rj]
        if r1[0] < r2[0]:
            # R1 starts first.
            actor_ranges[i][ri], actor_ranges[j][rj] = resolve_one_partial_overlap(r1, r2)
        else:
            # R2 starts first — call with args swapped.
            actor_ranges[j][rj], actor_ranges[i][ri] = resolve_one_partial_overlap(r2, r1)
    else:
        raise RuntimeError(
            f"Partial-overlap resolution did not converge after {MAX_ITERS} iterations."
        )

    # Ranges trimmed to start > end (degenerate) are discarded.
    for i in actor_ranges:
        actor_ranges[i] = [r for r in actor_ranges[i] if r[0] <= r[1]]

    # ==================================================================
    # STAGE 3 — Nesting resolution
    # ==================================================================
    # After stage 2, every cross-actor pair of ranges is either
    # disjoint or nested (one fully inside the other).  When nested,
    # we keep the smaller range (inner, more specific) and discard the
    # outer (larger).
    #
    # Tie-break: if both ranges span the same number of characters
    # (e.g. they are identical), the range belonging to the actor
    # with the lower numeric index is kept.
    #
    # We iterate because discarding an outer range can reveal a new
    # nesting pair that was previously hidden beneath it.

    def find_nesting(live):
        """The first range that contains another actor's range, scanning `live` in
        order for the outer range, then for the inner one: (outer, inner), or None."""
        for outer in live:
            for inner in live:
                if outer[0] != inner[0] and outer[2] <= inner[2] and inner[3] <= outer[3]:
                    return outer, inner
        return None

    for _it in range(MAX_ITERS):
        # A flat snapshot of all live ranges, (actor index, range index, start, end, chars).
        live = [(i, ri, r[0], r[1], char_len(r[0], r[1]))
                for i, ranges in actor_ranges.items() for ri, r in enumerate(ranges)]
        found = find_nesting(live)
        if found is not None:
            (i1, ri1, _, _, cl1), (i2, ri2, _, _, cl2) = found
            # Keep the smaller; if equal keep lower index.
            if cl1 < cl2 or (cl1 == cl2 and i1 < i2):
                actor_ranges[i2][ri2] = [-1, -1]   # tombstone inner
            else:
                actor_ranges[i1][ri1] = [-1, -1]   # tombstone outer

        # Sweep out tombstones before the next iteration. This also drops any range the
        # model gave with a negative start.
        for i in actor_ranges:
            actor_ranges[i] = [r for r in actor_ranges[i] if r[0] >= 0]

        if found is None:
            break
    else:
        raise RuntimeError(
            f"Nesting resolution did not converge after {MAX_ITERS} iterations."
        )

    # ==================================================================
    # STAGE 4 — Validation
    # ==================================================================
    # Confirm that no two ranges from different actors share even a
    # single segment.  Raises AssertionError if any overlap remains.

    all_final: list[tuple[int, int, int]] = [
        (i, r[0], r[1])
        for i, ranges in actor_ranges.items()
        for r in ranges
    ]
    for ii, (i1, a1, b1) in enumerate(all_final):
        for i2, a2, b2 in all_final[ii + 1:]:
            if i1 == i2:
                continue
            if max(a1, a2) <= min(b1, b2):
                raise AssertionError(
                    f"Overlap remains after resolution: "
                    f"actor {i1} [{a1},{b1}] overlaps actor {i2} [{a2},{b2}]"
                )

    # ==================================================================
    # Reconstruct AttributionResult
    # ==================================================================
    # Actors whose every range was discarded are omitted entirely.

    new_actors: list[Actor] = []
    for i, actor in enumerate(result.actors):
        remaining = [r for r in actor_ranges[i] if r[0] <= r[1]]
        if remaining:
            new_actors.append(Actor(
                canonical_name=actor.canonical_name,
                aliases=actor.aliases,
                descriptions=actor.descriptions,
                kind=actor.kind,
                segments=remaining,
                cues=actor.cues,
            ))
    return AttributionResult(actors=new_actors)


def extract_actor_attribution(segments: list, splits: list | None = None) -> AttributionResult:
    seg_ids = [seg["id"] for seg in segments]
    result = run_attribution(segments, seg_ids[0], seg_ids[-1], splits)
    log.debug("Ranges before range resolution:%s", format_ranges(result))
    resolved = resolve_actor_ranges(result, segments)
    log.debug("Ranges after range resolution:%s", format_ranges(resolved))
    return resolved


def step_2_attribute_actors(segments: list, splits: list | None = None) -> tuple[AttributionResult, str]:
    """Attribute the text. The splits made on the way are added to `splits`, for the output."""
    if splits is None:
        splits = []
    attribution = extract_actor_attribution(segments, splits)

    n = len(attribution.actors)
    print(f"Attribution -> {n} actor{'s' if n != 1 else ''} identified.")

    html_content = attribution_monitoring_html(attribution, segments, llm.active().model, splits)
    return attribution, html_content


ACTOR_COLORS = [
    "#ffd6a5",  # actor01 — soft orange
    "#caffbf",  # actor02 — soft green
    "#9bf6ff",  # actor03 — soft cyan
    "#a0c4ff",  # actor04 — soft blue
    "#bdb2ff",  # actor05 — soft purple
    "#ffc6ff",  # actor06 — soft pink
    "#fdffb6",  # actor07 — soft yellow
    "#ffadad",  # actor08 — soft red
]


def ranked_actors(attribution: AttributionResult) -> list[tuple[str, Actor]]:
    """The actors in the order of their first segment, each with its CSS class in the report:
    actor01, actor02, ... (their colours: `output.build_actor_styles`)."""
    ordered = sorted(
        attribution.actors,
        key=lambda actor: min((start for start, _ in actor.segments), default=float("inf"))
    )
    return [(f"actor{rank:02d}", actor) for rank, actor in enumerate(ordered, start=1)]


def segment_marks(ranked: list) -> dict[int, tuple[str, str]]:
    """The CSS class and actor name of each attributed segment, by segment id."""
    marks = {}
    for css_class, actor in ranked:
        for start, end in actor.segments:
            for seg_id in range(start, end + 1):
                marks[seg_id] = (css_class, actor.canonical_name)
    return marks


def segment_html(seg: dict, marks: dict) -> str:
    """A segment of the report's text, marked with its actor's colour when it has one."""
    text = html_lib.escape(seg["text"])
    if seg["id"] in marks:
        css_class, name = marks[seg["id"]]
        return f'<mark class="{css_class}" title="{html_lib.escape(name)}">{text}</mark>'
    return f'<span>{text}</span>'


def legend_html(ranked: list, *, with_kind: bool) -> str:
    """The list items of the actors' legend, with their aliases and descriptions, and their kinds if `with_kind`."""
    items = []
    for css_class, actor in ranked:
        also_names = " aka ".join(f'"{html_lib.escape(n)}"' for n in actor.aliases)
        also = f' <span>aka {also_names}</span>' if actor.aliases else ""
        described = "; ".join(html_lib.escape(d) for d in actor.descriptions)
        described = f' <span>— {described}</span>' if actor.descriptions else ""
        kind = f' ({html_lib.escape(str(actor.kind))})' if with_kind else ""
        items.append(
            f'  <li>'
            f'<mark class="{css_class}"><strong>{html_lib.escape(actor.canonical_name)}</strong></mark>{kind}{also}{described}'
            f'</li>'
        )
    return "\n".join(items)


def attribution_monitoring_html(
    attribution: AttributionResult,
    segments: list,
    model: str,
    splits=(),
) -> str:
    """Return attribution_content for the monitoring report.

    `splits` lists the splits made on the way (`run_attribution`).
    """
    method_description = (
        f"The fine-grained segments are sent to an LLM (<strong>{model}</strong>) "
        "that identifies every actor (person, organisation or document) "
        "quoted or referenced in the text and maps each one to the inclusive segment-ID ranges "
        "of what it said or wrote. "
        "<ul>"
        "<li><b>Context-window splitting.</b> When the total prompt would exceed the token budget, "
        "the segment list is recursively bisected at a sentence boundary; "
        "the two halves are attributed independently and their results merged by matching actor names. "
        "The same happens when the answer can't be used (cut off, empty or invalid) "
        "or the backend refuses the request as invalid.</li>"
        "<li><b>Range resolution (4 stages).</b> "
        "The goal is to ensure each segment is attributed to exactly 1 actor "
        "(by default base_author, the text's own voice) as an acceptable simplification. "
        "(1) Same-actor ranges that overlap or whose character gap falls below a threshold are merged. "
        "(2) Partial cross-actor overlaps are resolved by dropping the fewest characters from one side. "
        "(3) When one actor's range fully contains another's, the outer (larger) range is discarded. "
        "(4) The result is validated to confirm no cross-actor overlap survives.</li>"
        "</ul>"
    )

    ranked = ranked_actors(attribution)
    marks = segment_marks(ranked)
    marked_text = "".join(segment_html(seg, marks) for seg in segments)

    splits_html = ""
    if splits:
        items = "".join(
            f"<li>Segments {s['start']}–{s['end']}, split at segment {s['mid']}: "
            + ("too long for the context" if s["reason"] == "context"
               else f"unusable answer, <code>{html_lib.escape(s['error'])}</code>")
            + "</li>"
            for s in splits
        )
        splits_html = (f"\n<p><mark><strong>Attributed in parts:</strong></mark></p>"
                       f"\n<ul>{items}</ul>\n")

    attribution_content = f"""
<article><h3>Method</h3>{method_description}</article>
{splits_html}
<h3>Actors</h3>
<ul>
{legend_html(ranked, with_kind=True)}
</ul>

<p>{marked_text}</p>"""

    return attribution_content
