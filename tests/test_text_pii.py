"""Tokens, numbers and PII redaction. Expected values are worked out by hand from the inputs."""
from wpa.pii import luhn_ok, redact, redact_text
from wpa.text import approx_tokens, numbers, sentences, tokenize, truncate_words


def test_tokenize_keeps_versions_and_drops_stop_words():
    assert tokenize("The vote passed for Airflow 2.9.0rc3, see AIP-64!") == \
        ["vote", "passed", "airflow", "2.9.0rc3", "see", "aip", "64"]


def test_numbers_versions_ordinals_and_signs():
    assert numbers("Released 2.9.0rc3 on the 21st; 3 votes, +1 and 1.13.0.") == {"2.9.0rc3", "21", "3", "1", "1.13.0"}
    assert numbers("P-1a2b3c and v2") == set()          # digits inside identifiers are not numbers


def test_truncate_sentences_and_token_estimate():
    assert truncate_words("a b c d", 2) == "a b ..."
    assert truncate_words("a b", 2) == "a b"
    assert sentences("First one. Second one! third? Fourth") == ["First one.", "Second one! third?", "Fourth"]
    assert approx_tokens("abcdefghi") == 3                # ceil(9 / 4)


def test_email_and_phone_before_a_full_stop():
    r = redact("Mail alice@example.org or call +65 9123 4567.")
    assert r.text == "Mail [EMAIL] or call [PHONE]."
    assert r.counts == {"EMAIL": 1, "PHONE": 1}


def test_card_numbers_need_a_valid_luhn_checksum():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert redact("card 4111 1111 1111 1111 ok").text == "card [CARD] ok"
    assert "CARD" not in redact("card 4111 1111 1111 1112 ok").counts


def test_ids_ips_and_secrets():
    assert redact_text("NRIC S1234567D and SSN 123-45-6789") == "NRIC [ID] and SSN [ID]"
    assert redact_text("host 10.0.0.12 down") == "host [IP] down"
    assert redact_text("key sk-abcdefghijklmnop1234 here") == "key [SECRET] here"
    assert redact_text("sha 0123456789abcdef0123456789abcdef01234567") == "sha [SECRET]"


def test_urls_are_kept_except_secret_query_values():
    url = "https://lists.apache.org/thread/abcDEF1234567890abcdefGHIJ1234567890xyzw"
    assert redact_text(f"see {url} now") == f"see {url} now"
    assert redact_text("https://x.org/a?token=abc123&b=2") == "https://x.org/a?token=[SECRET]&b=2"


def test_numbers_that_are_not_contact_details_survive():
    text = "Airflow 2.8.3rc1 on 2024-03-04 at 10:00, PR 38123, total 1234567.89"
    assert redact_text(text) == text


def test_fin_numbers_are_redacted_like_nric_numbers():
    # added in review 2026-11-19: foreigners' FIN numbers start with F, G or M
    assert redact_text("FIN F1234567N, G7654321Q and M1234567X") == "FIN [ID], [ID] and [ID]"
