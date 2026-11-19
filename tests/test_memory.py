"""Long-term memory (isolation, redaction, expiry, deletion), commands, and the short-term window."""
from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage

from wpa.memory import LongTermMemory, MemoryCommands, conversation_window


def advance(clock, **kw):
    clock.iso = (datetime.fromisoformat(clock.iso) + timedelta(**kw)).isoformat()


def test_notes_are_per_user_and_redacted(clock):
    mem = LongTermMemory(clock=clock)
    a1 = mem.add("alice", "I prefer meetings at 3 pm")
    a2 = mem.add("alice", "My phone is +65 9123 4567")
    assert (a1.id, a2.id) == ("mem-00001", "mem-00002")
    assert a2.text == "My phone is [PHONE]" and a2.redactions == {"PHONE": 1}
    assert [i.id for i in mem.items("alice")] == ["mem-00002", "mem-00001"]       # newest first
    assert mem.items("bob") == [] and mem.search("bob", "meetings") == []
    assert mem.delete("bob", "mem-00001") is False and mem.forget("bob", "meetings 3 pm") == 0
    assert mem.delete_all("bob") == 0 and len(mem.items("alice")) == 2
    assert mem.items("alice")[0].redactions == {"PHONE": 1}                         # round-trips from SQLite


def test_expiry_default_ttl_and_purge(clock):
    mem = LongTermMemory(clock=clock, default_ttl_days=180)
    short = mem.add("alice", "short lived", ttl_days=1)
    forever = mem.add("alice", "kept forever", ttl_days=None)
    usual = mem.add("alice", "default ttl")
    assert forever.expires_at is None
    assert usual.created_at == "2026-12-01T01:00:00+00:00"          # 09:00 +08:00, stored in UTC
    assert usual.expires_at == "2027-05-30T01:00:00+00:00"          # + 180 days
    advance(clock, days=2)
    assert [i.id for i in mem.items("alice")] == [usual.id, forever.id]
    assert mem.purge_expired() == 1 and short.id not in [i.id for i in mem.items("alice")]
    advance(clock, days=200)
    assert [i.id for i in mem.items("alice")] == [forever.id]


def test_forget_matches_every_content_word(clock):
    mem = LongTermMemory(clock=clock)
    mem.add("alice", "I prefer meetings at 3 pm")
    mem.add("alice", "Team meetings are on Monday")
    mem.add("alice", "My manager is dana")
    assert mem.forget("alice", "the") == 0                   # stop words only: nothing to match
    assert mem.forget("alice", "meetings at 3 pm") == 1      # "meetings" alone would also hit the Monday note
    assert [i.text for i in mem.items("alice")] == ["My manager is dana", "Team meetings are on Monday"]
    assert mem.delete_all("alice") == 2 and mem.items("alice") == []


def test_per_user_cap_keeps_the_newest(clock):
    mem = LongTermMemory(clock=clock, max_items_per_user=3)
    for i in range(5):
        mem.add("alice", f"note {i}")
    mem.add("bob", "bob note")
    assert [i.text for i in mem.items("alice")] == ["note 4", "note 3", "note 2"]
    assert [i.text for i in mem.items("bob")] == ["bob note"]


def test_search_returns_everything_for_few_notes_then_ranks(clock):
    mem = LongTermMemory(clock=clock, inject_all_up_to=2)
    mem.add("alice", "I prefer meetings at 3 pm")
    mem.add("alice", "My manager is dana")
    assert len(mem.search("alice", "anything")) == 2
    mem.add("alice", "Code freeze is on 12 December")
    assert [i.text for i in mem.search("alice", "who is my manager")] == ["My manager is dana"]


def test_memory_commands(clock):
    mem = LongTermMemory(clock=clock)
    cmd = MemoryCommands(mem)
    assert cmd.handle("alice", "Hello there") is None
    assert cmd.handle("alice", "Remember that I prefer tea").text == "Saved: I prefer tea."
    saved = cmd.handle("alice", "Please remember my phone is 9123 4567")
    assert saved.text == "Saved: my phone is [PHONE]. I removed 1 phone before saving."
    assert cmd.handle("alice", "What do you remember about me?").text == \
        "Saved notes: my phone is [PHONE]; I prefer tea"
    assert cmd.handle("alice", "Forget my phone").text == "Deleted 1 saved note."
    assert cmd.handle("alice", "forget everything").text == "Deleted all 1 saved notes."
    assert cmd.handle("alice", "What do you know about me").text == "I have no saved notes about you."


def test_window_keeps_newest_turns_and_notes_older_user_turns():
    h = [HumanMessage("a" * 40), AIMessage("b" * 40), HumanMessage("c" * 40), AIMessage("d" * 40)]  # 10 tokens each
    kept, note = conversation_window(h, budget_tokens=25)
    assert [m.content[0] for m in kept] == ["c", "d"]
    assert note == "Earlier in this conversation the user said: " + "a" * 40
    kept, note = conversation_window(h, budget_tokens=45)
    assert len(kept) == 4 and note == ""
    assert conversation_window([], 100) == ([], "")
