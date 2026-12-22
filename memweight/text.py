"""Small text helpers shared by forgetting and correction handling."""
from __future__ import annotations

import re

SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"\w+")
_MASK_TAG = re.compile(r"\[[A-Z]+\]")
# Words too common to identify a fact.
_STOP = frozenset("""
a about after all also am an and any are as at be because been before being but by can cannot
could day did do does doing don for from get gets go going got had has have having he her here
him his how i if in into is it its just ll m me more most my never no not now of on one only or
our out over please re remember s she should so some t than that the their them then there
these they this those time to too up us ve very was we week well were what when where which who
why will with would year you your like likes love prefer favourite favorite live lives work name
named called instead actually really thing things
""".split())


def stem(word: str) -> str:
    """Crude singular, enough to match "peanut" with "peanuts"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def content_words(text: str) -> set[str]:
    """The words that identify what a sentence is about. Mask tags are ignored."""
    words = _WORD.findall(_MASK_TAG.sub(" ", text).lower().replace("\u2019", "'"))
    return {stem(w) for w in words if w not in _STOP and (len(w) > 1 or w.isdigit())}


def normalise(text: str) -> str:
    """For comparing sentences: lower case, single spaces, no closing punctuation."""
    return " ".join(text.split()).lower().rstrip(".!? ")


def sentences(text: str) -> list[str]:
    return [p.strip() for p in SENTENCES.split(text) if p.strip()]
