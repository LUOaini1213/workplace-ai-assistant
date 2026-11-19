"""PII redaction applied before text is stored in memory, written to the audit log or indexed.

Each detector replaces a match with a typed placeholder such as ``[EMAIL]``. Detectors run in a fixed
order so that a longer, more specific pattern (an email address) is replaced before a broader one
(a long digit run inside it) can see it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
# Secrets: provider-style keys and long hex/base64 tokens.
SECRET = re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{16,}\b|\b[A-Fa-f0-9]{32,}\b"
                    r"|\b(?=[A-Za-z0-9+/]*\d)(?=[A-Za-z0-9+/]*[A-Z])(?=[A-Za-z0-9+/]*[a-z])[A-Za-z0-9+/]{40,}={0,2}")
# Singapore NRIC/FIN and US SSN shapes.
NATIONAL_ID = re.compile(r"\b[STFGM]\d{7}[A-Z]\b|\b\d{3}-\d{2}-\d{4}\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
# Phone numbers: optional +country code, then digit groups separated by spaces or hyphens; at least 7
# digits. A sentence-final period may follow; a decimal point followed by a digit may not, and dots never
# separate groups, so "1234567.89" and version numbers are left alone.
PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ -]?)?(?:\(\d{1,4}\)[ -]?)?\d{3,4}[ -]?\d{3,4}(?:[ -]?\d{2,4})?"
                   r"(?!\w|\.\d)")


def luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass
class Redaction:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(self.counts)


URL = re.compile(r"https?://[^\s<>\"')\]]+")
URL_SECRET_PARAM = re.compile(r"([?&](?:token|key|secret|password|passwd|sig|signature|access_token|api_key)=)[^&#\s]+",
                              re.I)


def redact(text: str) -> Redaction:
    counts: dict[str, int] = {}

    def sub(pattern: re.Pattern, label: str, s: str, accept=None) -> str:
        def repl(m: re.Match) -> str:
            if accept is not None and not accept(m.group(0)):
                return m.group(0)
            counts[label] = counts.get(label, 0) + 1
            return f"[{label}]"
        return pattern.sub(repl, s)

    out = sub(EMAIL, "EMAIL", text)
    # URLs are kept (links are useful evidence) except secret-looking query values; the other
    # detectors do not look inside them, so long path segments are not mistaken for keys.
    urls: list[str] = []

    def keep_url(m: re.Match) -> str:
        url, n = URL_SECRET_PARAM.subn(lambda p: p.group(1) + "[SECRET]", m.group(0))
        if n:
            counts["SECRET"] = counts.get("SECRET", 0) + n
        urls.append(url)
        return f"\x00{len(urls) - 1}\x00"

    out = URL.sub(keep_url, out)
    out = sub(SECRET, "SECRET", out)
    out = sub(NATIONAL_ID, "ID", out)
    out = sub(IPV4, "IP", out)
    out = sub(CARD_CANDIDATE, "CARD", out, accept=lambda s: luhn_ok(re.sub(r"\D", "", s)))
    out = sub(PHONE, "PHONE", out, accept=lambda s: sum(c.isdigit() for c in s) >= 7)
    out = re.sub(r"\x00(\d+)\x00", lambda m: urls[int(m.group(1))], out)
    return Redaction(out, counts)


def redact_text(text: str) -> str:
    return redact(text).text
