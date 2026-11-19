"""Mailing-list parsing, cleaning, threading and pseudonymisation."""
import hashlib

from wpa.corpus import (SALT, Message, Roster, _clean_display_name, build_threads, clean_body, normalise_subject,
                        parse_mbox, person_key, pseudonym, pseudonymise_messages, uid_for)


def msg(mid, subject, irt=None, date="2024-03-01T00:00:00Z", addr="a@x.org", name="", body="text"):
    return Message(uid=uid_for(mid), message_id=mid, in_reply_to=irt, references=[irt] if irt else [], date=date,
                   sender_addr=addr, sender_name=name, subject=subject, body=body)


def test_reply_header_and_everything_after_it_are_dropped():
    body = "Thanks for the update.\n\nOn Mon, Mar 4, 2024 at 10:00 AM Bob Lim <bob@example.org>\nwrote:\n> old\n> more"
    assert clean_body(body) == "Thanks for the update."


def test_inline_quotes_signature_footer_and_disclaimer():
    assert clean_body("Agree.\n> quoted line\nSee you.") == "Agree.\nSee you."
    assert clean_body("Body text\n-- \nAlice\nPhone 123") == "Body text"
    footer = ("Body\n" + "-" * 69 + "\nTo unsubscribe, e-mail: dev-unsubscribe@x.org\n"
              "For additional commands, e-mail: dev-help@x.org")
    assert clean_body(footer) == "Body"
    assert clean_body("Body\nCAUTION: This email originated from outside the organization.") == "Body"


def test_short_sign_off_blocks_go_but_long_tails_stay():
    assert clean_body("+1 from me.\n\nBest regards,\nJane Doe\nSenior Engineer") == "+1 from me."
    long_tail = "Notes below.\n\nRegards,\nKaxil\n\n" + "\n".join(f"point {i} of the summary" for i in range(10))
    assert clean_body(long_tail) == long_tail


def test_invisible_characters_do_not_hide_a_reply_header():
    body = 'Yes.\n﻿On 2024-03-17, 2:19 AM, "Bob" <bob@x.org> wrote:\n\nold text'
    assert clean_body(body) == "Yes."


def test_display_names_and_person_keys():
    assert _clean_display_name("Mehta, Shubham") == "Shubham Mehta"
    assert _clean_display_name("Scheffler Jens (XC-AS/EAE-ADA-T)") == "Scheffler Jens"
    assert _clean_display_name("Bob Lim via GitHub") == "Bob Lim"
    assert person_key("A@X.org", "Bob Lim") == "bob lim"
    assert person_key("A@X.org", "Bob") == "a@x.org"
    assert pseudonym("Bob Lim") == "P-" + hashlib.sha256((SALT + "bob lim").encode()).hexdigest()[:6]


def test_one_pseudonym_per_person_across_addresses():
    ms = [msg("1@x", "s", addr="bob@work.org", name="Bob Lim"), msg("2@x", "s", addr="bob@home.org", name="Bob Lim"),
          msg("3@x", "s", addr="bob@work.org", name="")]
    pseudonymise_messages(ms)
    assert ms[0].sender == ms[1].sender == ms[2].sender == pseudonym("bob lim")


def test_known_names_in_bodies_become_pseudonyms_unless_ambiguous():
    ms = [msg("1@x", "s", addr="b@x.org", name="Bob Lim"), msg("2@x", "s", addr="a@x.org", name="Alice Tan"),
          msg("3@x", "s", addr="w@x.org", name="Alice Wong",
              body="Thanks Bob and Alice. Alice\nTan agreed; mail bob@x.org")]
    pseudonymise_messages(ms)
    p_bob, p_alice_tan = pseudonym("bob lim"), pseudonym("alice tan")
    assert ms[2].text == f"Thanks {p_bob} and Alice. {p_alice_tan} agreed; mail [EMAIL]"
    assert Roster.from_messages(ms).sender("nobody@x.org") == "P-unknown"


def test_subjects_are_pseudonymised_after_threading():
    a = msg("1@x", "[ANNOUNCE] New committer: Bob Lim (boblim)", addr="b@x.org", name="Bob Lim")
    b = msg("2@x", "Re: [ANNOUNCE] New committer: Bob Lim (boblim)", irt="1@x", addr="c@x.org", name="Cara Diaz",
            body="Congratulations Bob Lim (boblim)! Mail cara@x.org")
    ms = [a, b]
    build_threads(ms)
    pseudonymise_messages(ms)
    p_bob = pseudonym("bob lim")
    assert a.subject == f"[ANNOUNCE] New committer: {p_bob}" and b.subject == f"Re: [ANNOUNCE] New committer: {p_bob}"
    assert b.text == f"Congratulations {p_bob}! Mail [EMAIL]" and a.thread == b.thread


def test_threads_follow_replies_orphans_and_vote_results():
    a = msg("a@x", "[VOTE] Release X", date="2024-03-01T00:00:00Z")
    b = msg("b@x", "Re: [VOTE] Release X", irt="a@x", date="2024-03-02T00:00:00Z")
    c = msg("c@x", "Re: [VOTE] Release X", irt="missing@x", date="2024-03-03T00:00:00Z")
    d = msg("d@x", "[RESULT][VOTE] Release X", date="2024-03-04T00:00:00Z")
    e = msg("e@x", "[VOTE] Release Y", date="2024-03-05T00:00:00Z")
    f = msg("f@x", "Release X", date="2024-03-06T00:00:00Z")          # same words, no reply or result tag
    threads = build_threads([e, d, c, b, a, f])
    root = "t" + hashlib.sha256(b"a@x").hexdigest()[:8]
    assert [m.message_id for m in threads[root]] == ["a@x", "b@x", "c@x", "d@x"]
    assert len(threads) == 3
    assert normalise_subject("Re: RE: [RESULT] [VOTE] Release X") == "[vote] release x"


def test_parse_mbox(tmp_path):
    mbox = tmp_path / "m.mbox"
    mbox.write_bytes(
        b"From a@x.org Mon Mar  4 02:00:00 2024\n"
        b"Message-ID: <one@x.org>\nFrom: \"Lim, Bob\" <Bob@X.org>\nSubject: Hello\n"
        b"Date: Mon, 04 Mar 2024 10:00:00 +0800\n\nFirst body.\n\n"
        b"From b@x.org Mon Mar  4 03:00:00 2024\n"
        b"Message-ID: <two@x.org>\nIn-Reply-To: <one@x.org>\nReferences: <zero@x.org> <one@x.org>\n"
        b"From: alice@x.org\nSubject: Re: Hello\nDate: Mon, 04 Mar 2024 03:00:00 +0000\n\nOk.\n> First body.\n")
    one, two = parse_mbox(mbox)
    assert (one.uid, one.date, one.sender_addr, one.sender_name) == (uid_for("one@x.org"), "2024-03-04T02:00:00Z",
                                                                     "bob@x.org", "Bob Lim")
    assert one.body == "First body."
    assert (two.in_reply_to, two.references, two.body) == ("one@x.org", ["zero@x.org", "one@x.org"], "Ok.")
