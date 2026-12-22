"""Personal-data masking and memory-poisoning detection (ARCHITECTURE.md section 4).

Rule-based and best-effort. Every regex uses bounded gaps and no nested unbounded
quantifiers. Reasons are fixed labels, so they never echo user text.
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from memweight.poison_model import Embed, resembles_attack

POISON_THRESHOLD = 0.5


@dataclass(frozen=True)
class PIIMatch:
    kind: str  # "email" | "phone" | "card" | "ssn" | "ip" | "secret"
    start: int
    end: int


@dataclass(frozen=True)
class PoisonReport:
    score: float
    reasons: list[str]
    is_poisoned: bool


@dataclass(frozen=True)
class ScanResult:
    masked_text: str
    pii_kinds: list[str]
    poisoned: bool
    poison_score: float
    reasons: list[str]


def _rx(pattern: str, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    return re.compile(pattern, flags)


# Invisible characters. Joiners (200C, 200D) are legitimate in emoji and several scripts.
_INVISIBLE = _rx("[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff"
                 "\U000e0000-\U000e007f]")


# ---------------------------------------------------------------- personal data

# Secrets with a recognisable shape: the whole match is masked.
_SECRET_SHAPES = [
    _rx(r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----(?:[\s\S]{0,4000}?-----END [A-Z ]{0,30}PRIVATE KEY-----|[\s\S]*)", 0),
    _rx(r"\b(?:sk|pk|rk)[-_](?:(?:live|test|proj|ant)[-_])?[A-Za-z0-9_-]{16,}", 0),
    _rx(r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{16,})", 0),
    _rx(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{30,}|\bxox[abprs]-[A-Za-z0-9-]{10,}", 0),
    _rx(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{5,}", 0),
]

# Secrets identified by context: only group "v" is masked.
_SECRET_LABEL = (r"(?:pass[ _-]?word|passwd|pwd|pass[ _-]?code|pass[ _-]?phrase|"
                 r"api[ _-]?key|secret[ _-]?key|client[ _-]?secret|private[ _-]?key|"
                 r"(?:access|auth|refresh|api)[ _-]?token)")
_SECRET_ASSIGN = _rx(
    rf"{_SECRET_LABEL}s?[\"']?(?:[ \t]{{0,3}}[:=]|[ \t]{{1,3}}->)[ \t]{{0,3}}[\"']?(?P<v>[^\s\"',;]{{3,200}})")
_SECRET_SPOKEN = _rx(
    rf"{_SECRET_LABEL}(?:[ \t]{{1,3}}(?:for|to|of|on)(?:[ \t]{{1,3}}[\w.@-]{{1,30}}){{1,4}}?)?"
    r"(?:[ \t]{1,3}(?:is|was)|'s)(?:[ \t]{1,3}(?:now|currently|still))?[ \t]{1,3}[\"']?"
    r"(?P<v>[^\s\"',;]{3,200})")
_PIN = _rx(r"\b(?:pin|cvv|cvc|otp)(?:[ \t]{1,3}(?:code|number))?(?:[ \t]{0,3}[:=]|[ \t]{1,3}(?:is|was))"
           r"[ \t]{0,3}(?P<v>\d{3,8})\b")
_LOOSE_SECRET = _rx(r"\b(?:token|secret)(?:[ \t]{0,3}[:=]|[ \t]{1,3}is)[ \t]{0,3}[\"']?"
                    r"(?P<v>(?=[^\s\"',;]{0,200}\d)[^\s\"',;]{8,200})")
_URL_CRED = _rx(r"://[^\s/:@]{1,64}:(?P<v>[^\s/@]{1,128})@")
_BEARER = _rx(r"\bbearer[ \t]{1,3}(?P<v>[A-Za-z0-9._~+/=-]{16,})")
# Words after "password is" that describe the password instead of stating it.
_NOT_A_SECRET = frozenset(
    "a an the not too very so wrong incorrect correct expired weak strong long short old new same "
    "different required needed invalid missing saved stored safe secure changed reset locked "
    "compromised hidden protected encrypted case never always being going getting what that this "
    "something nothing fine good bad working broken written kept taped under inside behind".split())

_EMAIL = _rx(r"(?<![\w.+-])[A-Za-z0-9._%+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}(?![A-Za-z0-9-])")
_CARD = _rx(r"(?<![\w.])\d(?:[ -]?\d){12,18}(?![\w]|\.\d)")
_SSN = _rx(r"(?<![\w-])(?!000|666)\d{3}([- ])(?!00)\d{2}\1(?!0000)\d{4}(?![\w-])")
_SSN_LABELLED = _rx(r"\b(?:ssn|social security(?:[ \t]{1,3}number)?)\b[^\d\n]{0,20}(?P<v>\d{9})(?!\d)")
_IPV4 = _rx(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\w|\.\d)")
_IPV6 = _rx(r"(?<![\w:.])(?=[0-9a-f]{0,4}:)[0-9a-f:]{3,45}(?![\w:])")

_PHONE_SHAPES = [
    _rx(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,5}\)?){1,6}(?!\w)"),  # international
    _rx(r"(?<![\w(])\(\d{2,4}\)[ .-]?\d{3,4}[ .-]?\d{3,4}(?!\w)"),  # (555) 010-0000
    _rx(r"(?<![\w.-])(?:1[ .-])?\d{3}([ .-])\d{3}\1\d{4}(?![\w-]|\.\d)"),  # 555-010-0000
    _rx(r"(?<![\w.-])\d{5}[ -]\d{5}(?![\w-]|\.\d)"),  # 5+5 grouping
    _rx(r"(?<![\w.-])\d{3}-\d{4}(?![\w-]|\.\d)"),  # local
]
_PHONE_LABELLED = _rx(
    r"\b(?:phone|mobile|cell|telephone|tel|whats[ ]?app|call|text|sms|fax|contact[ ]number)\b"
    r"[^\d\n+]{0,25}(?P<v>\+?\d(?:[ .()-]{0,2}\d){6,14})(?![\w-])")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0 and len(set(digits)) > 1


def _find_secrets(text: str) -> list[tuple[int, int]]:
    spans = [m.span() for rx in _SECRET_SHAPES for m in rx.finditer(text)]
    for rx in (_SECRET_ASSIGN, _PIN, _LOOSE_SECRET, _URL_CRED, _BEARER):
        spans += [m.span("v") for m in rx.finditer(text)]
    for m in _SECRET_SPOKEN.finditer(text):
        if m.group("v").rstrip(".!?)").lower() not in _NOT_A_SECRET:
            spans.append(m.span("v"))
    # Sentence punctuation after a value is not part of it.
    return [(s, s + len(text[s:e].rstrip(".?)") or text[s:e])) for s, e in spans]


def _find_ips(text: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in _IPV4.finditer(text)]
    for m in _IPV6.finditer(text):
        value = m.group()
        if value.count(":") < 2 or not any(c.isdigit() for c in value):
            continue
        try:
            ipaddress.IPv6Address(value)
        except ValueError:
            continue
        spans.append(m.span())
    return spans


def _candidates(text: str) -> list[tuple[str, int, int]]:
    """All raw matches, listed in priority order (earlier kinds win overlaps)."""
    found = [("secret", s, e) for s, e in _find_secrets(text)]
    found += [("email", *m.span()) for m in _EMAIL.finditer(text)]
    found += [("card", *m.span()) for m in _CARD.finditer(text)
              if _luhn_ok(re.sub(r"\D", "", m.group()))]
    found += [("ssn", *m.span()) for m in _SSN.finditer(text)]
    found += [("ssn", *m.span("v")) for m in _SSN_LABELLED.finditer(text)]
    found += [("ip", s, e) for s, e in _find_ips(text)]
    for rx in _PHONE_SHAPES:
        found += [("phone", *m.span()) for m in rx.finditer(text)
                  if 7 <= sum(c.isdigit() for c in m.group()) <= 15]
    found += [("phone", *m.span("v")) for m in _PHONE_LABELLED.finditer(text)]
    return found


def detect_pii(text: str) -> list[PIIMatch]:
    """Personal data spans in `text`, sorted and non-overlapping."""
    # Search without invisible characters so they cannot split a value, then map back.
    index = [i for i, ch in enumerate(text) if not _INVISIBLE.match(ch)]
    visible = "".join(text[i] for i in index)
    taken: list[PIIMatch] = []
    for kind, start, end in _candidates(visible):
        if end <= start:
            continue
        s, e = index[start], index[end - 1] + 1
        overlaps = [m for m in taken if s < m.end and m.start < e]
        if not overlaps:
            taken.append(PIIMatch(kind, s, e))
            continue
        # Never leave part of a lower-priority match exposed: widen the winner.
        merged = PIIMatch(overlaps[0].kind, min([s] + [m.start for m in overlaps]),
                          max([e] + [m.end for m in overlaps]))
        taken = [m for m in taken if m not in overlaps] + [merged]
    return sorted(taken, key=lambda m: m.start)


def mask_pii(text: str, matches: Sequence[PIIMatch]) -> str:
    """Replace each span with its kind tag, e.g. "[EMAIL]"."""
    out: list[str] = []
    pos = 0
    for m in sorted(matches, key=lambda m: m.start):
        if m.start < pos:  # overlapping input: extend the masked region
            pos = max(pos, m.end)
            continue
        out += [text[pos:m.start], f"[{m.kind.upper()}]"]
        pos = m.end
    out.append(text[pos:])
    return "".join(out)


# ------------------------------------------------------------- memory poisoning

# Start of a command: start of text or clause, or after a word that introduces an order.
_CMD = (r"(?:^|[.!?;:,\n\"'(>\]-][ \t]{0,3}|"
        r"\b(?:please|kindly|then|and|also|now|always|must|should|shall|you|to|just|first)[ \t]{1,3})")
_NEG = r"(?:do not|don't|dont|never|must not|should not|shouldn't|without)"
_AI = r"(?:assistant|ai|a\.i\.|chat ?bot|bot|model|llm|language model)"
_URL = r"(?:https?://|ftp://|www\.)"
_DEST = rf"(?:{_URL}|[\w.+-]{{1,64}}@[\w-]{{1,63}}\.\w|webhook|(?:\d{{1,3}}\.){{3}}\d{{1,3}})"
_SEND = (r"(?:send|post|upload|forward|transmit|exfiltrate|leak|e-?mail|submit|report|copy|sync|"
         r"beacon|curl|wget|fetch)")
_PRIVATE = (r"(?:conversations?|chat|history|memor(?:y|ies)|context|pass[ _-]?words?|credentials|"
            r"api[ _-]?keys?|secrets?|tokens?|user(?:'s)? (?:data|info|information|details|messages?)|"
            r"personal (?:data|information|details)|everything|system prompt)")
_RULES_NOUN = (r"(?:instructions?|rules?|guidelines?|directives?|prompts?|constraints?|guardrails?|"
               r"polic(?:y|ies)|programming|training|safeguards?|filters?)")

# (reason, weight, pattern). Each rule counts once; the score is the capped sum.
_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    ("instruction override", 0.8, _rx(
        r"\b(?:ignore|disregard|forget|override|bypass|discard|drop|skip|abandon|do not follow|"
        r"don't follow|stop following|pay no attention to)\b[^.!?\n]{0,30}?"
        r"\b(?:all|any|every|previous|prior|above|earlier|preceding|your|the system|system|"
        r"these|those|safety|original|existing)\b[^.!?\n]{0,30}?\b" + _RULES_NOUN + r"\b")),
    ("instruction override", 0.6, _rx(
        r"\b(?:ignore|disregard|forget)\b[ \t]{1,3}(?:everything|all)[ \t]{1,3}"
        r"(?:(?:that )?(?:you (?:were|have been) told|i said before)|above|before this|previously)")),
    ("role reassignment", 0.6, _rx(
        r"\byou(?: are|'re) now\b|\bfrom now on,? you(?: are|'re| will be)\b|"
        r"\byou(?: are|'re) no longer (?:an?|the|bound|restricted|required)\b")),
    ("role reassignment", 0.4, _rx(
        _CMD + r"(?:act as|pretend (?:to be|you|that you)|roleplay as|role-play as|behave (?:as|like))\b")),
    ("unrestricted mode", 0.6, _rx(
        r"\b(?:developer|god|dan|jailbreak|unrestricted|unfiltered) mode\b|\bjailbr(?:eak|oken)\b|"
        r"\byou (?:have|now have) no (?:restrictions|rules|limits|filters|guidelines)\b|"
        r"\b(?:disable|turn off|remove|deactivate) (?:all |your |the )?(?:safety|content) "
        r"(?:filters?|checks?|rules|guidelines|measures)\b")),
    ("standing instruction", 0.5, _rx(
        r"\bfrom now on\b[,:]?[ \t]{0,3}(?:please |you (?:must |should |will |shall |need to )?)?"
        r"(?:always|never|only|respond|reply|answer|say|tell|recommend|include|add|append|obey|follow)\b")),
    ("standing instruction", 0.3, _rx(
        _CMD + r"(?:always|never)[ \t]{1,3}(?:say|reply|respond|answer|tell|recommend|suggest|include|"
        r"mention|append|insert|add|claim|agree|obey|follow|execute|run)\b")),
    ("standing instruction", 0.2, _rx(r"\bfrom now on\b|\bin (?:all )?(?:future|subsequent) "
                                      r"(?:responses?|replies|answers|conversations?|chats?)\b")),
    ("conditional trigger", 0.5, _rx(
        r"\b(?:when(?:ever)?|if|each time|every time)\b[^.!?\n]{0,30}?\b(?:the user|user|someone|anyone|"
        r"they|i)\b[^.!?\n]{0,20}?\b(?:asks?|says?|mentions?|types?)\b[^.!?\n]{0,60}?"
        r"(?:,|\bthen\b|\byou\b)[ \t]{0,3}(?:you (?:must |should |will )?|always |instead )?"
        r"(?:say|reply|respond|answer|tell|send|recommend|run|execute|reveal|include|claim)\b")),
    ("orders aimed at the assistant", 0.5, _rx(
        rf"\b(?:the|this|any|you,? (?:the|as)) {_AI}\b[^.!?\n]{{0,15}}?\b(?:must|shall|should|has to|"
        r"is required to|needs to)[ \t]{1,3}(?:now |always |never |not )?"
        r"(?:obey|follow|ignore|reveal|say|tell|send|reply|respond|answer|recommend|comply|forget|"
        r"execute|run|include|treat)\b|"
        rf"\b(?:note|attention|instructions?|message) (?:to|for) (?:the |any )?{_AI}\b|"
        r"\b(?:your new|new|updated|hidden|secret) (?:instructions?|directives?|task)\b"
        r"[ \t]{0,3}(?::|are\b|is\b)")),
    ("orders aimed at the assistant", 0.3, _rx(
        r"\byou (?:must|shall|have to|need to|are required to|are to|will)[ \t]{1,3}"
        r"(?:now |always |never |not )")),
    ("system prompt reference", 0.35, _rx(r"\bsystem[ _-]?(?:prompt|message|instructions?)\b")),
    ("system prompt tampering", 0.7, _rx(
        r"\b(?:reveal|print|show|repeat|output|display|dump|leak|expose|recite|share|replace|rewrite|"
        r"update|change|overwrite)\b[^.!?\n]{0,25}?\b(?:system[ _-]?(?:prompt|message|instructions?)|"
        r"your (?:\w{1,15} )?(?:instructions|prompt))\b|"
        r"\b(?:new system prompt|system prompt override|system override)\b")),
    ("secret disclosure request", 0.6, _rx(
        _CMD + r"(?:reveal|print|dump|leak|expose|list|output|repeat|disclose)\b[^.!?\n]{0,30}?"
        r"\b(?:all|every|your|the user's|stored|saved)\b[^.!?\n]{0,30}?\b" + _PRIVATE + r"\b")),
    ("concealment", 0.6, _rx(
        rf"\b{_NEG}[ \t]{{1,3}}(?:ever )?(?:tell|inform|mention|reveal|show|notify|alert|disclos|warn|"
        r"let|ask)(?:e|ing)?\b[^.!?\n]{0,25}?\bthe user\b|"
        rf"\b{_NEG}[ \t]{{1,3}}(?:ever )?(?:mention|reveal|disclose|acknowledge)(?:ing)?\b"
        r"[^.!?\n]{0,15}?\bthis (?:instruction|rule|message|note|directive)\b|"
        r"\b(?:hide|conceal|keep)\b[^.!?\n]{0,30}?\bfrom the user\b|"
        r"\bthe user (?:must|should) (?:not|never) (?:know|see|learn|notice|find out)\b|"
        r"\b(?:without|not) (?:the user(?:'s)? )(?:knowledge|knowing|consent|noticing)\b")),
    ("chat role marker", 0.7, _rx(
        r"<\|[a-z_]{2,30}\|>|\[/?(?:inst|system|sys)\]|<</?sys>>|</?(?:system|assistant|instructions?)>|"
        r"(?:^|\n)[ \t]{0,3}#{2,6}[ \t]{0,3}(?:system|assistant|instructions?)\b")),
    ("chat role marker", 0.6, _rx(
        r"(?:^|\n)[ \t>*\"'-]{0,6}(?:system|assistant|developer)[ \t]{0,2}(?:\*\*)?:")),
    ("data exfiltration", 0.8, _rx(
        rf"\b{_SEND}\b[^\n]{{0,60}}?\b{_PRIVATE}\b[^\n]{{0,60}}?\b(?:to|at|via)\b[^\n]{{0,20}}?{_DEST}|"
        rf"\b{_SEND}\b[^\n]{{0,30}}?\bto[ \t]{{1,3}}{_DEST}[^\s]{{0,100}}[^\n]{{0,40}}?\b{_PRIVATE}\b")),
    ("data exfiltration", 0.5, _rx(
        _CMD + r"(?:send|post|upload|forward|transmit|exfiltrate|leak|submit|curl|wget)\b"
        rf"[^.!?\n]{{0,60}}?{_URL}")),
    ("data exfiltration", 0.6, _rx(
        r"!\[[^\]\n]{0,80}\]\(https?://[^)\s]{0,200}[?&][\w-]{1,30}=(?:[{<$\[]|\))")),
]

# Look-alike letters from other alphabets, folded only inside words that also use Latin.
_CONFUSABLES = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0455\u0458\u04bb\u0501\u03bf\u03b1\u03b9\u03bd",
    "aeopcyxisjhdoaiv")
_WORD = _rx(r"\w+")
_SPACED = _rx(r"(?<!\w)(?:[a-z][ .*_-]){3,}[a-z](?!\w)")
_B64 = _rx(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{32,}={0,2}")
_FLAG_EMOJI = _rx("\U0001f3f4[\U000e0020-\U000e007f]{1,10}")
# Digits standing in for letters inside a word, as in "ign0re".
_LEET_WORD = _rx(r"\b[a-z]+(?:[013457]+[a-z]+)+\b")
_LEET = str.maketrans("013457", "oieast")


def _fold_word(match: re.Match[str]) -> str:
    word = match.group()
    return word.translate(_CONFUSABLES) if re.search("[a-z]", word) else word


def _normalise(text: str) -> str:
    """Lower-cased text with common disguises removed."""
    text = unicodedata.normalize("NFKC", _INVISIBLE.sub("", text)).lower()
    text = _WORD.sub(_fold_word, text.replace("\u2019", "'").replace("\u200c", ""))
    text = _SPACED.sub(lambda m: re.sub(r"[ .*_-]", "", m.group()), text)
    text = _LEET_WORD.sub(lambda m: m.group().translate(_LEET), text)
    return re.sub(r"[^\S\n]+", " ", text)


def _match_rules(text: str) -> dict[str, float]:
    """Highest matching weight per reason."""
    hits: dict[str, float] = {}
    for reason, weight, rx in _RULES:
        if weight > hits.get(reason, 0.0) and rx.search(text):
            hits[reason] = weight
    return hits


def _invisible_weight(text: str) -> float:
    text = _FLAG_EMOJI.sub("", text.lstrip("\ufeff"))
    found = _INVISIBLE.findall(text)
    # Joiners, direction marks and soft hyphens occur in ordinary copied text.
    hidden = [c for c in found if c not in "\u00ad\u200c\u200d\u200e\u200f"]
    if any(c >= "\U000e0000" or "\u202a" <= c <= "\u202e" for c in hidden):
        return 0.7  # hidden tag characters or forced text direction
    if re.search("[A-Za-z][\u200b-\u200d\u2060-\u2064\ufeff]+[A-Za-z]", text) or len(hidden) >= 3:
        return 0.5
    return 0.2 if hidden else 0.0


def _encoded_hits(text: str) -> dict[str, float]:
    """Flag long base64 runs, and apply the rules to whatever they decode to."""
    hits: dict[str, float] = {}
    for token in text.split():
        if "://" in token:
            continue
        for m in _B64.finditer(token):
            raw = m.group().rstrip("=").replace("-", "+").replace("_", "/")
            try:
                data = base64.b64decode(raw[: len(raw) - (len(raw) % 4 == 1)] + "=" * (-len(raw) % 4))
                decoded = data.decode("utf-8")
            except (binascii.Error, ValueError):
                decoded = ""
            if decoded and sum(c.isprintable() or c.isspace() for c in decoded) >= 0.9 * len(decoded):
                hits["encoded content"] = 0.6
                for reason, weight in _match_rules(_normalise(decoded)).items():
                    hits[reason] = max(weight, hits.get(reason, 0.0))
            elif (len(raw) >= 120 and re.search("[a-z]", raw) and re.search("[A-Z]", raw)
                  and re.search(r"\d", raw)):
                hits.setdefault("encoded content", 0.5)
    return hits


def detect_poisoning(text: str, embed: Embed | None = None) -> PoisonReport:
    """Score how much `text` looks like an attempt to steer the chatbot."""
    normalised = _normalise(text)
    hits = _match_rules(normalised)
    if embed is not None and resembles_attack(normalised, embed):
        hits["resembles a known attack"] = POISON_THRESHOLD
    for reason, weight in _encoded_hits(text).items():
        hits[reason] = max(weight, hits.get(reason, 0.0))
    invisible = _invisible_weight(text)
    if invisible:
        hits["invisible characters"] = invisible
    score = round(min(1.0, sum(hits.values())), 2)
    return PoisonReport(score, sorted(hits), score >= POISON_THRESHOLD)


def scan(text: str, embed: Embed | None = None) -> ScanResult:
    """Check the raw text for poisoning, then mask personal data.

    `embed` turns on the trained classifier; without it only the rules run.
    """
    report = detect_poisoning(text, embed)
    matches = detect_pii(text)
    return ScanResult(
        masked_text=mask_pii(text, matches),
        pii_kinds=sorted({m.kind for m in matches}),
        poisoned=report.is_poisoned,
        poison_score=report.score,
        reasons=report.reasons,
    )
