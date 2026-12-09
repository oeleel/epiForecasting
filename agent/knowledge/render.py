"""KNOWN FACTS prompt block (design doc `knowledge-bank-design.md` section 6).

Retrieved entries reach the LLM as one compact, deterministic text block. This
module is the only place that block is formatted, so the improve loop, the
adapter's domain context, and the `knowledge query` CLI render byte-identical
text for the same entries.

Format
------
    KNOWN FACTS (knowledge bank; [C]=curated [D]=derived [E]=experiential):
    - [C, high] Season onset = 3 consecutive weeks of increase above threshold T.
    - [C, high] Loss weight lambda>1 ... -> try reweight_training_samples(dimension=peak)
    - [E, low, 1 run] input_size=52 on NHITS regressed WIS ~4x vs 26 (decline).

Invariants
----------
- One line per entry, in the order given (the store's query already ranks).
- The tag is `[<provenance letter>, <confidence>]`; experiential entries with
  a known `n_observations` add `, N run(s)`, because for them the count is the
  number of runs behind the claim. Curated and derived counts are not runs
  and are not shown.
- `payload.recommendation` renders as ` -> try <action>(<k>=<v>, ...)` with
  every param in authoring order, or ` -> no adapter action yet` for
  `not_yet_available`, so the LLM sees a concrete move or an explicit gap.
  With `catalog_guardrails` given (the active model's catalog, as
  `guardrails_by_action(catalog)`), an action the model does not offer renders
  as ` -> needs <action>, not available for this model`, and a recommended
  value outside the action's numeric guardrail renders as ` -> needs
  <action>(...), outside this model's range: <param> must be in [lo, hi]`. A
  model must never be told to try a move its catalog would reject.
  A string param value that is not a plain token (`PLAIN_TOKEN_PATTERN`:
  letters, digits, `_ . -`) is quoted with `repr`, so a value such as
  `">1, to be learned"` cannot read as an operator plus a dangling param.
- `omitted > 0` appends a final `- (N more matching entries omitted; ...)`
  line: a truncated block must say so, never silently drop the tail.
- `llm_gloss` is appended as ` [interpretation: ...]`: always marked, never a
  bare claim (design section 5).
- The empty case renders `EMPTY_BLOCK`, never an empty string, so a prompt
  can never silently lose its knowledge section.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from agent.knowledge.schema import PROVENANCES, RECOMMENDATION_NOT_YET_AVAILABLE, KnowledgeEntry

__all__ = [
    "DEFAULT_HEADER",
    "EMPTY_BLOCK",
    "GLOSS_MARKER",
    "PLAIN_TOKEN_PATTERN",
    "PROVENANCE_TAGS",
    "guardrails_by_action",
    "render_entry_line",
    "render_known_facts",
]

PROVENANCE_TAGS: Mapping[str, str] = {"curated": "C", "derived": "D", "experiential": "E"}
assert tuple(PROVENANCE_TAGS) == PROVENANCES, "PROVENANCE_TAGS must cover every provenance"

DEFAULT_HEADER = (
    "KNOWN FACTS (knowledge bank; "
    + " ".join(f"[{tag}]={prov}" for prov, tag in PROVENANCE_TAGS.items())
    + "):"
)
EMPTY_BLOCK = "(knowledge bank: no matching entries)"
GLOSS_MARKER = "interpretation"
_NOT_YET_AVAILABLE_TEXT = "no adapter action yet"
_NOT_OFFERED_TEXT = "not available for this model"
_OUT_OF_RANGE_TEXT = "outside this model's range"

# A string param value rendered bare; anything else (spaces, commas, `>`,
# `=`, quotes) is repr-quoted so the `k=v, k=v` list stays unambiguous.
PLAIN_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _format_value(value: Any) -> str:
    if isinstance(value, str) and not PLAIN_TOKEN_PATTERN.match(value):
        return repr(value)
    return str(value)


def _format_params(params: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={_format_value(value)}" for key, value in params.items())


def _omitted_line(omitted: int) -> str:
    noun = "entry" if omitted == 1 else "entries"
    return f"- ({omitted} more matching {noun} omitted; narrow the retrieval context)"


def guardrails_by_action(catalog: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """`{action name: its guardrails}` for an adapter's action catalog."""
    return {entry["name"]: entry.get("guardrails") or {} for entry in catalog}


def _numeric_bounds(guardrail: Any) -> tuple[float, float] | None:
    """`(lo, hi)` when a guardrail is a numeric range, else None (choices, unresolved)."""
    if not isinstance(guardrail, (tuple, list)) or len(guardrail) != 2:
        return None
    lo, hi = guardrail
    if not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in (lo, hi)):
        return None
    return lo, hi


def _range_violation(
    action: str, params: Mapping[str, Any], guardrails: Mapping[str, Any]
) -> str | None:
    """`<param> must be in [lo, hi]` for the first recommended value outside its range.

    Params are matched to guardrails by name; `adjust_hyperparameter` is the one
    action whose `value` is bounded by the guardrail of the param it names.
    """
    checks = list(params.items())
    if action == "adjust_hyperparameter" and "name" in params and "value" in params:
        checks = [(str(params["name"]), params["value"])]
    for key, value in checks:
        bounds = _numeric_bounds(guardrails.get(key))
        if bounds is None or not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        lo, hi = bounds
        if not lo <= value <= hi:
            return f"{key} must be in [{lo}, {hi}]"
    return None


def _render_recommendation(
    rec: Mapping[str, Any], catalog_guardrails: Mapping[str, Mapping[str, Any]] | None
) -> str:
    action = rec["action"]
    if action == RECOMMENDATION_NOT_YET_AVAILABLE:
        return f" -> {_NOT_YET_AVAILABLE_TEXT}"
    call = f"{action}({_format_params(rec['params'])})"
    if catalog_guardrails is None:
        return f" -> try {call}"
    if action not in catalog_guardrails:
        return f" -> needs {action}, {_NOT_OFFERED_TEXT}"
    violation = _range_violation(action, rec["params"], catalog_guardrails[action])
    if violation is not None:
        return f" -> needs {call}, {_OUT_OF_RANGE_TEXT}: {violation}"
    return f" -> try {call}"


def render_entry_line(
    entry: KnowledgeEntry,
    *,
    catalog_guardrails: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """One `- [tag] statement` line for an entry.

    `catalog_guardrails` is the active model's catalog as
    `guardrails_by_action(catalog)`; None (the CLI, which has no model) renders
    every recommendation as `try`.
    """
    tag_parts = [PROVENANCE_TAGS[entry.provenance], entry.confidence]
    n_obs = entry.evidence.get("n_observations")
    if entry.provenance == "experiential" and n_obs is not None:
        tag_parts.append(f"{n_obs} run" if n_obs == 1 else f"{n_obs} runs")
    line = f"- [{', '.join(tag_parts)}] {entry.statement}"
    rec = entry.recommendation
    if rec is not None:
        line += _render_recommendation(rec, catalog_guardrails)
    if entry.llm_gloss is not None:
        line += f" [{GLOSS_MARKER}: {entry.llm_gloss}]"
    return line


def render_known_facts(
    entries: Iterable[KnowledgeEntry],
    *,
    header: str = DEFAULT_HEADER,
    omitted: int = 0,
    catalog_guardrails: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """The KNOWN FACTS block for `entries`, or `EMPTY_BLOCK` when there are none.

    `omitted` is how many matching entries the caller's query limit cut off;
    when > 0 the block ends with an explicit omitted-count line.
    `catalog_guardrails` is passed to `render_entry_line`.
    """
    if not isinstance(omitted, int) or isinstance(omitted, bool) or omitted < 0:
        raise ValueError(f"render_known_facts: omitted must be an integer >= 0, got {omitted!r}")
    lines = [render_entry_line(entry, catalog_guardrails=catalog_guardrails) for entry in entries]
    if not lines:
        return EMPTY_BLOCK
    if omitted > 0:
        lines.append(_omitted_line(omitted))
    return "\n".join([header, *lines])
