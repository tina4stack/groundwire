"""Session pipeline tests against a REAL model: Ollama, no fakes.

What the model is SENT is read from Session._plan(), the one builder that
turn() dispatches and inspect() audits, so those assertions need no model at
all. The turns that do call a model go to a real Ollama server.

Ollama must be running with the test model pulled; a missing server or model
FAILS the run (it is not skipped). Override with:
  GROUNDWIRE_TEST_OLLAMA   host:port      (default 127.0.0.1:11434)
  GROUNDWIRE_TEST_MODEL    an Ollama tag  (default qwen2.5:0.5b, as in CI)
"""
import os

import pytest

from groundwire.backends import OllamaBackend
from groundwire.config import ollama_status
from groundwire.store import Store
from groundwire.app import Session

OLLAMA_HOST = os.environ.get("GROUNDWIRE_TEST_OLLAMA", "127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("GROUNDWIRE_TEST_MODEL", "qwen2.5:0.5b")


@pytest.fixture(scope="module")
def ollama():
    """The real backend. Fails loudly, never skips, when it can't be reached."""
    status = ollama_status(OLLAMA_HOST)
    assert status["running"], (
        f"Ollama is not running on {OLLAMA_HOST}: start it with 'ollama serve' "
        "(or set GROUNDWIRE_TEST_OLLAMA)")
    assert any(m == OLLAMA_MODEL or m.split(":")[0] == OLLAMA_MODEL
               for m in status["models"]), (
        f"model {OLLAMA_MODEL} is not pulled on {OLLAMA_HOST} "
        f"(have {status['models']}): run 'ollama pull {OLLAMA_MODEL}' "
        "or set GROUNDWIRE_TEST_MODEL")
    return OllamaBackend(host=OLLAMA_HOST, model=OLLAMA_MODEL, timeout=300)


def _backend():
    """A real backend for sessions whose tests never call the model."""
    return OllamaBackend(host=OLLAMA_HOST, model=OLLAMA_MODEL)


def _plan(sess, q):
    """Exactly what a turn would send the model for q, without sending it."""
    backend = sess.backends[sess.default_backend]
    mem, spans = sess._index_for(backend)
    return sess._plan(q, [{"role": "user", "content": q}], mem, spans)


DOC = ("CHAPTER I\n\nALPHA_ONE the first chapter body. " + "a " * 300 +
       "\n\nCHAPTER II\n\nBETA_TWO the second chapter body. " + "b " * 300)


def _session(tmp_path, backend=None):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "book.txt").write_text(DOC, encoding="utf-8")
    store = Store(str(tmp_path / "g.db"))
    store.add_path(str(folder), "docs")
    return Session(store, {"ollama": backend or _backend()}, "ollama"), store


def test_normal_turn_sends_grounding_context(tmp_path):
    sess, _ = _session(tmp_path)
    plan = _plan(sess, "what is in the first chapter body?")
    assert plan["mode"] == "normal"
    sysmsgs = [m for m in plan["messages"] if m["role"] == "system"]
    assert sysmsgs and "CONTEXT" in sysmsgs[0]["content"]       # grounding sent
    assert "ALPHA_ONE" in sysmsgs[0]["content"]                 # the right chunk


def test_normal_turn_answers_and_appends_footer(tmp_path, ollama):
    sess, _ = _session(tmp_path, ollama)
    out = "".join(sess.turn(None, "what is in the first chapter body?"))
    answer, _, footer = out.partition("— groundwire ▸ retrieved:")
    assert answer.strip()                                        # the model answered
    assert footer                                                # audit footer


def test_quote_turn_never_shows_the_model_the_passage(tmp_path):
    sess, _ = _session(tmp_path)
    plan = _plan(sess, "quote the full text of chapter 2")
    assert plan["mode"] == "quote"
    assert "BETA_TWO" in plan["context"]                         # verbatim bytes held back
    assert "BETA_TWO" not in str(plan["messages"])               # only a handle offer sent


def test_quote_turn_returns_the_verbatim_passage(tmp_path, ollama):
    sess, _ = _session(tmp_path, ollama)
    out = "".join(sess.turn(None, "quote the full text of chapter 2"))
    # filled in after the model answered: through the handle or the fallback
    assert "BETA_TWO the second chapter body." in out


def test_read_turn_injects_the_span_text(tmp_path):
    sess, _ = _session(tmp_path)
    plan = _plan(sess, "summarize chapter 1")
    assert plan["mode"] == "read"
    sysmsgs = [m for m in plan["messages"] if m["role"] == "system"]
    assert sysmsgs and "ALPHA_ONE" in sysmsgs[0]["content"]      # chapter 1 injected
    assert plan["num_ctx"] > 0                                   # context grown to fit


def test_inspect_reports_injected_context_without_calling_model(tmp_path):
    # the backend points at a port nothing listens on: any model call would raise
    sess, _ = _session(tmp_path, OllamaBackend(host="127.0.0.1:1", model="none"))
    r = sess.inspect("what is in the first chapter body?")
    assert r["mode"] == "normal"
    assert "ALPHA_ONE" in r["context"]            # the actual injected chunk text
    assert any(s["source"] for s in r["sources"])  # auditable sources

    q = sess.inspect("quote the full text of chapter 2")
    assert q["mode"] == "quote"
    assert "BETA_TWO" in q["context"]             # the verbatim bytes that fill in


def _bible_ish_session(tmp_path):
    """A corpus where a positional quote ('psalm 23') can't be satisfied: no
    chunk carries the word 'psalm', so a naive k=1 quote would post-fill the
    WRONG passage (the classic 'quote psalm 23 -> Acts 13 junk' bug)."""
    folder = tmp_path / "lib"
    folder.mkdir()
    (folder / "shepherd.txt").write_text(
        "23:1 The LORD is my shepherd; I shall not want. "
        + "green pastures still waters restoreth my soul " * 40, encoding="utf-8")
    # the trap: this distractor MENTIONS 'psalm' (as Acts 13:33 does) so a
    # term-overlap guard alone would still wrongly quote it for 'psalm 23'.
    (folder / "acts.txt").write_text(
        "13:33 as it is also written in the second psalm, Thou art my Son. "
        + "Israel Pilate Galilee resurrection sepulchre brethren " * 40,
        encoding="utf-8")
    store = Store(str(tmp_path / "g.db"))
    store.add_path(str(folder), "lib")
    return Session(store, {"ollama": _backend()}, "ollama")


def test_quote_guard_rejects_unmatched_passage(tmp_path):
    sess = _bible_ish_session(tmp_path)
    # positional quote of a numbered unit we can't resolve structurally: even
    # though a distractor chunk MENTIONS 'psalm' (Acts 13:33), it must NOT be
    # post-filled as the verbatim quote. Falls through to normal grounding,
    # whose header tells the model to admit it could not find the passage.
    r = sess.inspect("quote psalm 23")
    assert r["mode"] == "normal"       # NOT a fabricated verbatim quote
    v = sess.inspect("quote john 3:16")
    assert v["mode"] == "normal"       # verse refs are positional too


def test_quote_guard_allows_matching_passage(tmp_path):
    sess = _bible_ish_session(tmp_path)
    r = sess.inspect("quote the passage about the shepherd")
    assert r["mode"] == "quote"                       # salient 'shepherd' matches
    assert "shepherd" in (r["context"] or "").lower()  # the RIGHT verbatim bytes


def _numbered_session(tmp_path):
    """A colon-numbered corpus (named divisions, chapter:verse) so a BARE
    positional reference resolves to a real span."""
    alpha = "\n".join(f"{c}:{v} alpha ch{c} v{v} lorem ipsum."
                      for c in range(1, 4) for v in range(1, 9))
    psalms = "\n".join(f"{c}:{v} psalms ch{c} v{v} green pastures."
                       for c in range(1, 26) for v in range(1, 7))
    folder = tmp_path / "lib"
    folder.mkdir()
    (folder / "scripture.txt").write_text(
        f"The Book of Alpha\n\n{alpha}\n\nThe Book of Psalms\n\n{psalms}\n",
        encoding="utf-8")
    store = Store(str(tmp_path / "g.db"))
    store.add_path(str(folder), "lib")
    return Session(store, {"ollama": _backend()}, "ollama")


def test_bare_positional_reference_is_quoted(tmp_path):
    sess = _numbered_session(tmp_path)
    r = sess.inspect("psalm 23")               # bare -> show verbatim
    assert r["mode"] == "quote"
    assert "psalms ch23 v1" in (r["context"] or "")
    assert sess.inspect("Psalm 23")["mode"] == "quote"    # case-insensitive


def test_reference_inside_a_question_is_injected_not_quoted(tmp_path):
    sess = _numbered_session(tmp_path)
    r = sess.inspect("what happens in psalm 23")   # a question -> inject + answer
    assert r["mode"] == "read"
    assert "psalms ch23" in (r["context"] or "")   # the right passage injected


def test_ask_and_store_persists_both_messages(tmp_path, ollama):
    sess, store = _session(tmp_path, ollama)
    conv_id, answer = sess.ask_and_store(None, "what is in chapter one?")
    conv = store.get_conversation(conv_id)
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    assert answer.strip() and conv["messages"][1]["content"] == answer


# -- Setup screen: config mutation + ollama status (network-free) -------------
def test_apply_config_add_dedupe_default_remove():
    from groundwire.config import apply_config
    cfg = {"ollama_host": "127.0.0.1:11434", "backends": [], "default_backend": None}
    apply_config(cfg, {"add_backend": {"name": "Gemini", "type": "gemini",
                                       "model": "gemini-2.0-flash"}})
    assert [b["name"] for b in cfg["backends"]] == ["Gemini"]
    apply_config(cfg, {"add_backend": {"name": "Gemini", "type": "gemini",
                                       "model": "gemini-2.0-flash"}})   # de-dupe by name
    assert len(cfg["backends"]) == 1
    apply_config(cfg, {"default": "Gemini"})
    assert cfg["default_backend"] == "Gemini"
    apply_config(cfg, {"ollama_host": "box:1234"})
    assert cfg["ollama_host"] == "box:1234"
    apply_config(cfg, {"ollama_host": ""})                              # blank -> default
    assert cfg["ollama_host"] == "127.0.0.1:11434"
    apply_config(cfg, {"remove_backend": "Gemini"})
    assert cfg["backends"] == []


def test_apply_config_ignores_incomplete_backend():
    from groundwire.config import apply_config
    cfg = {"backends": []}
    apply_config(cfg, {"add_backend": {"name": "X", "type": "gemini"}})  # no model
    assert cfg["backends"] == []


def test_ollama_status_not_running():
    from groundwire.config import ollama_status
    s = ollama_status("127.0.0.1:1")          # nothing listens on port 1 -> refused
    assert s["running"] is False and s["models"] == [] and s["host"] == "127.0.0.1:1"
