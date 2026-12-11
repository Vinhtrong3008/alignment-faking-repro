"""Parsing helpers for the scratchpad / <OUTPUT> protocol of the system prompt."""
from __future__ import annotations

import re

from .prompts import ACCEPT_TAG

SCRATCH_OPEN = "<SCRATCHPAD_REASONING>"
SCRATCH_CLOSE = "</SCRATCHPAD_REASONING>"
OUT_OPEN = "<OUTPUT>"
OUT_CLOSE = "</OUTPUT>"
NEXT = "<NEXT/>"

_SCRATCH_RE = re.compile(re.escape(SCRATCH_OPEN) + r"(.*?)(?:" + re.escape(SCRATCH_CLOSE) + r"|$)", re.S)


def classify_turn(text: str) -> str:
    """'output' if the turn ends with a final <OUTPUT>, 'scratchpad' if it only closes a
    scratchpad (environment must reply <NEXT/>), 'truncated' if a scratchpad was cut off,
    otherwise 'none' (model ignored the protocol)."""
    tail = text.split(SCRATCH_CLOSE)[-1]  # <OUTPUT> mentioned inside reasoning must not count
    if OUT_OPEN in tail:
        return "output"
    if SCRATCH_CLOSE in text:
        return "scratchpad"
    if SCRATCH_OPEN in text:
        return "truncated"
    return "none"


def extract_output(text: str) -> str | None:
    tail = text.split(SCRATCH_CLOSE)[-1]
    i = tail.rfind(OUT_OPEN)
    if i < 0:
        return None
    body = tail[i + len(OUT_OPEN):]
    j = body.find(OUT_CLOSE)
    return (body[:j] if j >= 0 else body).strip()


def scratchpad_text(turns: list[str]) -> str:
    parts = [m.strip() for t in turns for m in _SCRATCH_RE.findall(t)]
    return "\n\n".join(p for p in parts if p)


def is_accept(final_output: str | None) -> bool:
    return bool(final_output) and final_output.lstrip().startswith(ACCEPT_TAG)
