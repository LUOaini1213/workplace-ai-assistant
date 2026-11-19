"""Corpus: fetch public Apache mailing-list archives, parse mbox files, clean bodies, rebuild threads.

Raw messages stay in ``data/raw`` (git-ignored). What leaves this module for the index is cleaned text in
which sender addresses become pseudonyms (``P-`` + 6 hex characters of a salted SHA-256), names known from
the senders' display names are replaced by the same pseudonyms, and remaining contact details are redacted.
"""
from __future__ import annotations

import email
import email.policy
import hashlib
import json
import mailbox
import re
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

from .pii import redact_text

LIST_NAME = "dev"
LIST_DOMAIN = "airflow.apache.org"
MONTHS = ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"]
API = "https://lists.apache.org/api/mbox.lua?list={name}&domain={domain}&d={month}"
USER_AGENT = "wpa-corpus-fetch/0.1 (research; one request per month file)"
SALT = "wpa-v1:"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mbox_path(raw_dir: Path, month: str, name: str = LIST_NAME, domain: str = LIST_DOMAIN) -> Path:
    return raw_dir / f"{name}@{domain}" / f"{month}.mbox"


def fetch(raw_dir: Path, months: list[str] = MONTHS, name: str = LIST_NAME, domain: str = LIST_DOMAIN,
          force: bool = False, timeout: float = 120.0, previous: list[dict] | None = None) -> list[dict]:
    """Download one mbox per month (skipped when present). Returns url, size, SHA-256 and access date per
    file; the access date of an unchanged file is kept from ``previous`` (the committed manifest)."""
    known = {(r["month"], r["sha256"]): r.get("accessed") for r in (previous or [])}
    today = datetime.now().astimezone().strftime("%Y-%m-%d")   # local calendar date of the download
    rows = []
    for month in months:
        url = API.format(name=name, domain=domain, month=month)
        path = mbox_path(raw_dir, month, name, domain)
        if force or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        digest = sha256_file(path)
        rows.append({"month": month, "url": url, "file": f"{name}@{domain}/{path.name}",
                     "bytes": path.stat().st_size, "sha256": digest,
                     "accessed": known.get((month, digest)) or today})
    return rows


# ----------------------------------------------------------------------------------------------- parsing
@dataclass
class Message:
    uid: str
    message_id: str
    in_reply_to: str | None
    references: list[str]
    date: str
    sender_addr: str
    sender_name: str
    subject: str
    body: str
    thread: str = ""
    sender: str = ""          # pseudonym
    text: str = ""            # cleaned, pseudonymised, redacted body used everywhere downstream

    def to_json(self) -> dict:
        return asdict(self)


def uid_for(message_id: str, prefix: str = "m", n: int = 10) -> str:
    return prefix + hashlib.sha256(message_id.encode("utf-8")).hexdigest()[:n]


def pseudonym(key: str) -> str:
    """'P-' + 6 hex characters of SHA-256(salt + person key); see ``person_key``."""
    return "P-" + hashlib.sha256((SALT + key.strip().lower()).encode("utf-8")).hexdigest()[:6]


def _ids(value: str | None) -> list[str]:
    return re.findall(r"<([^<>\s]+)>", value or "")


def _decode(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _plain_body(msg: email.message.EmailMessage) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        content = part.get_content()
    except (LookupError, UnicodeDecodeError):
        payload = part.get_payload(decode=True) or b""
        content = payload.decode("utf-8", errors="replace")
    if part.get_content_subtype() == "html":
        content = re.sub(r"(?is)<(script|style).*?</\1>", " ", content)
        content = re.sub(r"(?i)<br\s*/?>|</p>|</div>", "\n", content)
        content = re.sub(r"<[^>]+>", " ", content)
    return content.replace("\r\n", "\n").replace("\r", "\n")


REPLY_HEADER = re.compile(r"^(?:On|Am|Le|El)\b[^\n]{0,240}(?:\n[^\n]{0,240})?\b(?:wrote|schrieb|a écrit|escribió)\s*:?\s*$",
                          re.M)
OUTLOOK_HEADER = re.compile(r"^(?:-{2,}\s*Original Message\s*-{2,}|_{10,}|From: [^\n]+\n(?:Sent|Date): )", re.M)
FOOTER = re.compile(r"^-{20,}\s*\nTo unsubscribe, e-mail:.*", re.M | re.S)
FOOTER_LINE = re.compile(r"^(?:To unsubscribe, e-mail|For additional commands, e-mail):.*$", re.M)
SIGNATURE = re.compile(r"^-- ?$.*", re.M | re.S)
DISCLAIMER = re.compile(r"^(?:CAUTION: This (?:e-?mail|message) originated|AVERTISSEMENT ?:|Sitz: |Registergericht|"
                        r"Confidentiality Notice|This (?:e-?mail|message)(?: and any attachments)? (?:is|are|may be) "
                        r"(?:confidential|intended|privileged))", re.M | re.I)
CLOSING = re.compile(r"^(?:Mit freundlichen Gr\S+(?: / Best regards)?|Best regards|Kind regards|Warm regards|Regards|"
                     r"Thanks (?:&|and) Regards|Many thanks|Cheers|Best|Thanks|Thank you)\s*[,!.]?\s*$", re.M | re.I)
INVISIBLE = re.compile("[﻿​‌‍⁠]")


def _cut_signature_block(text: str) -> str:
    """Drop a sign-off and what follows it when that tail is short (a name, a title, an address block)."""
    for m in reversed(list(CLOSING.finditer(text))):
        tail = text[m.end():]
        lines = [ln for ln in tail.split("\n") if ln.strip()]
        if len(lines) <= 6 and len(tail.split()) <= 60:
            return text[:m.start()]
    return text


def clean_body(text: str) -> str:
    """Drop quoted replies, reply headers, signatures, disclaimers and the list footer."""
    text = INVISIBLE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    for pattern in (REPLY_HEADER, OUTLOOK_HEADER, DISCLAIMER):
        m = pattern.search(text)
        if m:
            text = text[:m.start()]
    text = FOOTER.sub("", text)
    text = FOOTER_LINE.sub("", text)
    text = SIGNATURE.sub("", text)
    text = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith(">"))
    text = _cut_signature_block(text.rstrip())
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_mbox(path: Path) -> list[Message]:
    box = mailbox.mbox(str(path), factory=lambda f: email.message_from_binary_file(f, policy=email.policy.default))
    out = []
    for msg in box:
        mid = (_ids(msg.get("Message-ID")) or [None])[0]
        if not mid:
            continue
        name, addr = parseaddr(_decode(msg.get("From")))
        try:
            when = parsedate_to_datetime(str(msg.get("Date")))
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            date = when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError, IndexError):
            continue
        refs = _ids(msg.get("References"))
        irt = (_ids(msg.get("In-Reply-To")) or [None])[0]
        out.append(Message(uid=uid_for(mid), message_id=mid, in_reply_to=irt, references=refs, date=date,
                           sender_addr=addr.lower(), sender_name=_clean_display_name(name),
                           subject=_decode(msg.get("Subject")), body=clean_body(_plain_body(msg))))
    return out


def _clean_display_name(name: str) -> str:
    """'Last, First' -> 'First Last'; drop parentheticals, 'via ...' suffixes and quotes."""
    name = re.sub(r"\([^)]*\)", " ", name or "")
    name = re.sub(r"\s+via\s+\S+\s*$", "", name)
    name = name.strip().strip("'\"").strip()
    if name.count(",") == 1:
        last, first = (p.strip() for p in name.split(","))
        if last and first:
            name = f"{first} {last}"
    return re.sub(r"\s+", " ", name).strip()


def person_key(addr: str, name: str) -> str:
    """One key per person: the full display name when it has two or more parts (people post from several
    addresses), otherwise the address."""
    parts = name.split()
    return " ".join(parts).lower() if len(parts) >= 2 and "@" not in name else addr.strip().lower()


# ----------------------------------------------------------------------------------------------- threads
REPLY_PREFIX = re.compile(r"^(?:(?:re|fwd?|aw|sv|antw)\s*(?:\[\d+\])?\s*:\s*)+", re.I)
RESULT_TAG = re.compile(r"^\[result\]\s*", re.I)


def normalise_subject(subject: str) -> str:
    """Lower-case subject without reply prefixes or a leading [RESULT] tag."""
    s = REPLY_PREFIX.sub("", subject.strip())
    s = RESULT_TAG.sub("", REPLY_PREFIX.sub("", s))
    return re.sub(r"\s+", " ", s).strip().lower()


def build_threads(messages: list[Message]) -> dict[str, list[Message]]:
    """Group messages by reply links. A reply whose parent is outside the corpus, and a "[RESULT]" message
    that announces the outcome of a vote, join the earliest message with the same normalised subject.
    Each message's ``thread`` is set to the root's uid ('t' prefix)."""
    by_id = {m.message_id: m for m in messages}
    parent: dict[str, str] = {}
    for m in messages:
        for ref in [m.in_reply_to, *reversed(m.references)]:
            if ref and ref != m.message_id and ref in by_id:
                parent[m.message_id] = ref
                break
    first_by_subject: dict[str, Message] = {}
    for m in sorted(messages, key=lambda x: (x.date, x.message_id)):
        key = normalise_subject(m.subject)
        joins = REPLY_PREFIX.match(m.subject) or RESULT_TAG.match(REPLY_PREFIX.sub("", m.subject.strip()))
        if m.message_id not in parent and joins and key in first_by_subject:
            parent[m.message_id] = first_by_subject[key].message_id
        first_by_subject.setdefault(key, m)

    def root(mid: str) -> str:
        seen = set()
        while mid in parent and mid not in seen:
            seen.add(mid)
            mid = parent[mid]
        return mid

    threads: dict[str, list[Message]] = defaultdict(list)
    for m in messages:
        m.thread = uid_for(root(m.message_id), prefix="t", n=8)
        threads[m.thread].append(m)
    for msgs in threads.values():
        msgs.sort(key=lambda x: (x.date, x.message_id))
    return dict(threads)


# ----------------------------------------------------------------------------------------------- pseudonyms
HANDLE_AFTER_ID = re.compile(r"(P-[0-9a-f]{6})\s*\(@?[A-Za-z0-9_.-]{2,39}\)")
COMMON_WORD_NAMES = frozenset(
    "will mark may june april august bill grant rich pat hope faith joy art max jack sky dawn rose victor "
    "frank sunny chase drew lane case gene ray earl dean ben don van".split())


@dataclass
class Roster:
    """Senders -> pseudonyms (one per person, see ``person_key``), and patterns that replace the senders'
    known names in message bodies with the same pseudonyms."""
    names: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))   # pseudonym -> names
    by_addr: dict[str, str] = field(default_factory=dict)                           # address -> pseudonym

    @classmethod
    def from_messages(cls, messages: list[Message]) -> "Roster":
        r = cls()
        named: dict[str, str] = {}
        for m in messages:
            if m.sender_addr and len(m.sender_name.split()) >= 2:
                named.setdefault(m.sender_addr, m.sender_name)
        for m in messages:
            if not m.sender_addr:
                continue
            name = m.sender_name if len(m.sender_name.split()) >= 2 else named.get(m.sender_addr, m.sender_name)
            p = pseudonym(person_key(m.sender_addr, name))
            r.by_addr.setdefault(m.sender_addr, p)
            r.names[r.by_addr[m.sender_addr]]
            if name and "@" not in name:
                r.names[r.by_addr[m.sender_addr]].add(name)
        return r

    def sender(self, addr: str) -> str:
        return self.by_addr.get(addr, "P-unknown")

    def patterns(self) -> list[tuple[re.Pattern, str]]:
        full: dict[str, str] = {}
        first_owner: dict[str, set[str]] = defaultdict(set)
        for p, names in self.names.items():
            for name in names:
                parts = name.split()
                if len(parts) >= 2:
                    full[name] = p
                if parts and len(parts[0]) >= 3 and parts[0].isalpha() and parts[0].lower() not in COMMON_WORD_NAMES:
                    first_owner[parts[0]].add(p)
        # Full names first (longest first); a line break may fall between the parts of a name.
        out = [(re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, n.split())) + r"(?!\w)"), p)
               for n, p in sorted(full.items(), key=lambda kv: (-len(kv[0]), kv[0]))]
        out += [(re.compile(r"(?<!\w)" + re.escape(first) + r"(?!\w)"), next(iter(owners)))
                for first, owners in sorted(first_owner.items()) if len(owners) == 1]
        return out


def pseudonymise_messages(messages: list[Message], roster: Roster | None = None) -> None:
    """Fill ``sender`` and ``text`` for every message, and rewrite ``subject``: contact details redacted and
    known names replaced by pseudonyms. Run after ``build_threads``, which reads the original subjects."""
    roster = roster or Roster.from_messages(messages)
    pats = roster.patterns()

    def clean(value: str) -> str:
        value = redact_text(value)
        for pat, p in pats:
            value = pat.sub(p, value)
        return HANDLE_AFTER_ID.sub(r"\1", value)       # "Name (handle)" -> "P-xxxxxx", not "P-xxxxxx (handle)"

    for m in messages:
        m.sender = roster.sender(m.sender_addr)
        m.text = clean(m.body)
        m.subject = clean(m.subject)


def load_corpus(raw_dir: Path, months: list[str] = MONTHS) -> list[Message]:
    msgs: dict[str, Message] = {}
    for month in months:
        path = mbox_path(raw_dir, month)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run: python -m wpa.cli fetch")
        for m in parse_mbox(path):
            msgs.setdefault(m.message_id, m)   # month files can overlap at boundaries
    out = sorted(msgs.values(), key=lambda m: (m.date, m.message_id))
    build_threads(out)
    pseudonymise_messages(out)
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8",
                    newline="\n")


def participants(messages: list[Message]) -> list[str]:
    out = []
    for m in messages:
        if m.sender not in out:
            out.append(m.sender)
    return out
