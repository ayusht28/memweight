"""Spot when a new fact replaces an older one.

A wrong replacement hides a true fact, so this stays cautious. A new fact replaces
an old one only when (1) it is the same sentence, (2) both fill the same single-value
slot, such as "my manager is ...", or (3) it says something changed AND is close
enough to the old fact. Replaced facts are kept as history and can be restored.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from memweight.pair_model import load_model, outdated_probability, pair_features
from memweight.store import Memory
from memweight.text import content_words, normalise

# Both values were chosen on experiments/updates_train.py only (see DECISIONS.md).
CUE_THRESHOLD = 0.70
OVERLAP_WEIGHT = 0.5
SUGGEST_FLOOR = 0.35  # looser than automatic replacement, because a person confirms

_CUE = re.compile(
    r"\b(?:now|instead|no longer|not \w+(?: \w+)? any ?more|switched|moved|changed|change of plan|"
    r"actually|update[ds]?|correction|reset|rescheduled|cancell?ed|extended|reassigned|rebooked|"
    r"shifted|renamed|replaced|from now|these days|got pushed|promoted)\b", re.IGNORECASE)
_ADDITIVE = re.compile(r"\b(?:also|as well|too|another|other|either|in addition)\b", re.IGNORECASE)
_LEAD = re.compile(r"^(?:actually|correction|update|heads up|no|sorry)\s*[,:]\s*", re.IGNORECASE)
_SLOT = re.compile(r"^(?:my|our|the) (?P<slot>[\w' ]{2,40}?) (?:is|are)\b", re.IGNORECASE)
_VERB_SLOT = re.compile(r"^(?:i|we) (?:now )?(?P<slot>live in|work at|work as|work for)\b",
                        re.IGNORECASE)
# Slots a person can have more than one of.
_MANY = frozenset("friend cousin brother sister son daughter child kid pet dog cat bird colleague "
                  "neighbour neighbor classmate aunt uncle niece nephew hobby allergy".split())


def slot_of(text: str) -> str | None:
    """What a simple statement is the value of, e.g. "manager" or "live in"."""
    plain = _LEAD.sub("", text.strip())
    if match := _VERB_SLOT.match(plain):
        return match.group("slot").lower()
    if match := _SLOT.match(plain):
        words = content_words(match.group("slot")) or set(match.group("slot").lower().split())
        if words & _MANY or match.group("slot").lower().endswith("s"):
            return None
        return " ".join(match.group("slot").lower().split())
    return None


def similarity(new_text: str, vector: np.ndarray, old: Memory) -> float:
    new_words, old_words = content_words(new_text), content_words(old.text)
    smaller = min(len(new_words), len(old_words))
    overlap = len(new_words & old_words) / smaller if smaller else 0.0
    return float(old.embedding @ vector) + OVERLAP_WEIGHT * overlap


def pair_flags(old: str, new: str) -> tuple[bool, bool, bool]:
    slot = slot_of(new)
    return (bool(_CUE.search(new)), bool(_ADDITIVE.search(new)),
            slot is not None and slot == slot_of(old))


def find_replaced(
    text: str, vector: np.ndarray, active: Sequence[Memory], *,
    threshold: float = CUE_THRESHOLD, learned: bool = False,
) -> list[Memory]:
    """The active memories that `text` supersedes (usually none or one)."""
    plain = normalise(text)
    same = [m for m in active if normalise(m.text) == plain]
    if _ADDITIVE.search(text):
        return same
    slot = slot_of(text)
    if slot is not None:
        matching = same + [m for m in active if m not in same and slot_of(m.text) == slot]
        if matching:
            return matching
    if same or not active:
        return same
    # Only the closest fact is a candidate, so one message cannot wipe out several.
    best = max(active, key=lambda m: (similarity(text, vector, m), m.id))
    closeness = similarity(text, vector, best)
    if _CUE.search(text) and closeness >= threshold:
        return [best]
    model = load_model() if learned else None
    if model is not None and closeness >= model["floor"]:
        features = pair_features(best.text, text, best.embedding, vector,
                                 pair_flags(best.text, text))
        if outdated_probability(features) >= model["threshold"]:
            return [best]
    return []


def suggest_replaced(
    text: str, vector: np.ndarray, active: Sequence[Memory], *, limit: int = 3,
) -> list[Memory]:
    """Facts the new text might be an update of. The user decides; nothing changes here."""
    ranked = sorted(((similarity(text, vector, m), m.id, m) for m in active), reverse=True)
    return [m for score, _, m in ranked[:limit] if score >= SUGGEST_FLOOR]
