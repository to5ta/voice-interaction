"""The chat mode: sentence streaming, conversation memory, and the loop.

The model itself is never loaded here — a 470 MB GGUF would make the suite
useless as a quick check, and what can actually break is the plumbing around
it: where sentences are cut, what the model is told about earlier turns, and
whether the microphone stays muted while the robot talks.

Run with: pytest
"""

import io
import json
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from voice_interaction import audio
from voice_interaction import chat as chat_module
from voice_interaction import config as cfg
from voice_interaction.chat import ChatApp
from voice_interaction.llm import Responder, clean_for_speech, sentences

from conftest import FakeMicrophone, needs_models, quiet, to_mic_rate


# --- Sentence streaming ---------------------------------------------------

def test_sentences_are_emitted_as_they_complete():
    stream = iter(["Mir geht", " es gut.", " Und selbst", "?"])
    assert list(sentences(stream)) == ["Mir geht es gut.", "Und selbst?"]


def test_numbers_and_abbreviations_do_not_end_a_sentence():
    text = "Das sind 3.5 Grad, z.B. heute. Und morgen mehr."
    assert list(sentences([text])) == ["Das sind 3.5 Grad, z.B. heute.", "Und morgen mehr."]


def test_short_fragments_are_not_spoken_separately():
    """'Ja.' on its own would just add a gap before the rest of the answer."""
    assert list(sentences(["Ja. Gerne doch."])) == ["Ja. Gerne doch."]


def test_an_answer_without_punctuation_still_arrives():
    assert list(sentences(["kein satzende in sicht"])) == ["kein satzende in sicht"]


def test_markdown_and_emoji_are_stripped():
    """Small models produce them however firmly the system prompt forbids it,
    and Piper would read the marks out loud."""
    assert clean_for_speech("**Hallo** \U0001F600 \n- erstens") == "Hallo - erstens"


# --- Conversation memory --------------------------------------------------

class ScriptedResponder(Responder):
    """A Responder whose llama.cpp call is replaced by a canned token stream."""

    def __init__(self, tokens, **kwargs):
        super().__init__(**kwargs)
        self.tokens = tokens
        self.prompts = []

    def _complete(self, text):
        self.prompts.append(self._messages(text))
        return iter([{"choices": [{"delta": {"content": token}}]} for token in self.tokens])


def test_a_finished_answer_is_remembered():
    responder = ScriptedResponder(["Mir ", "geht ", "es ", "gut."])
    assert responder.reply("wie geht es dir") == "Mir geht es gut."

    responder.reply("und sonst")
    roles = [m["role"] for m in responder.prompts[1]]
    assert roles == ["system", "user", "assistant", "user"]
    assert responder.prompts[1][1]["content"] == "wie geht es dir"
    assert responder.prompts[1][2]["content"] == "Mir geht es gut."


def test_an_abandoned_answer_is_not_remembered():
    """Ctrl+C mid-sentence must not leave half a turn in the history."""
    responder = ScriptedResponder(["Erstens ist alles gut. ", "Zweitens auch."])
    stream = responder.stream("wie geht es dir")
    next(stream)
    stream.close()

    responder.reply("und sonst")
    assert [m["role"] for m in responder.prompts[1]] == ["system", "user"]


def test_history_can_be_switched_off():
    responder = ScriptedResponder(["Alles gut."], history_turns=0)
    responder.reply("wie geht es dir")
    responder.reply("und sonst")
    assert [m["role"] for m in responder.prompts[1]] == ["system", "user"]


def test_history_is_bounded():
    """A robot left running for a day must not grow its prompt all day."""
    responder = ScriptedResponder(["Alles gut."], history_turns=2)
    for i in range(5):
        responder.reply(f"frage {i}")
    # system + two remembered exchanges + the new question
    assert len(responder.prompts[-1]) == 1 + 2 * 2 + 1


# --- Model and device selection -------------------------------------------

def test_the_model_stays_on_the_cpu_by_default():
    """A Nano's GPU belongs to the vision pipeline, so offload is opt-in."""
    assert Responder().gpu_layers == 0


def test_model_and_gpu_choice_reach_the_responder():
    app = ChatApp(lang="de", llm_model="qwen2.5-7b", gpu_layers=-1, n_threads=8)
    assert app.responder.model.name == "qwen2.5-7b"
    assert app.responder.gpu_layers == -1
    assert app.responder.n_threads == 8


# --- Asking a llama-server -------------------------------------------------

@pytest.fixture
def llm_server():
    """A stand-in for llama-server that records requests and can refuse them."""
    state = types.SimpleNamespace(requests=[], refuse=0, url=None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            state.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if state.refuse:
                state.refuse -= 1
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"exceeds the available context size")
                return
            self.send_response(200)
            self.end_headers()
            deltas = [{"role": "assistant"}, {"content": "Mir geht"}, {"content": " es schön."}, {}]
            for delta in deltas:
                event = json.dumps({"choices": [{"delta": delta}]}, ensure_ascii=False)
                self.wfile.write(f"data: {event}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def test_a_server_answers_without_a_local_model(llm_server):
    responder = Responder(server_url=llm_server.url + "/")
    responder.load()
    assert responder.reply("wie geht es dir") == "Mir geht es schön."
    responder.reply("und sonst")
    roles = [m["role"] for m in llm_server.requests[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_a_full_context_on_the_server_drops_the_history(llm_server):
    responder = Responder(server_url=llm_server.url)
    responder.reply("wie geht es dir")
    llm_server.refuse = 1
    assert responder.reply("und sonst") == "Mir geht es schön."
    assert [m["role"] for m in llm_server.requests[-1]["messages"]] == ["system", "user"]


def test_a_missing_server_is_reported_at_startup():
    with pytest.raises(SystemExit, match="No LLM server"):
        Responder(server_url="http://127.0.0.1:9").load()


# --- The loop -------------------------------------------------------------

class FakeResponder:
    """Stands in for the LLM inside ChatApp."""

    system_prompt = "Du bist ein Roboter."
    answer = ["Mir geht es gut.", "Und dir?"]

    def __init__(self, **kwargs):
        self.model = types.SimpleNamespace(name="fake")
        self.n_threads = 1
        self.gpu_layers = 0
        self.server_url = None
        self.max_tokens = 32
        self.asked = []

    def load(self, wait_sec=0):
        pass

    def stream(self, text):
        self.asked.append(text)
        yield from self.answer


@pytest.fixture
def no_llm(monkeypatch):
    """ChatApp with the model replaced — no GGUF, no llama-cpp-python."""
    responder = FakeResponder()
    monkeypatch.setattr(chat_module, "Responder", lambda **kwargs: responder)
    monkeypatch.setattr(chat_module.models, "require_llm", lambda name=None: None)
    return responder


@needs_models
def test_chat_speaks_every_sentence_of_the_answer(monkeypatch, no_llm, spoken_phrase):
    mic = FakeMicrophone(np.concatenate([quiet(1.2, 1), spoken_phrase, quiet(2.0, 2)]))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    spoken = []
    monkeypatch.setattr(audio, "play_wav", lambda wav_bytes, device=None: spoken.append(wav_bytes))

    assert ChatApp(lang="de", show_partial=False).run() == 0

    assert "roboter" in no_llm.asked[0], "the transcript never reached the model"
    assert len(spoken) == len(FakeResponder.answer), "not every sentence was spoken"
    # The first sentence must be audible, not an empty buffer.
    played, rate = audio.wav_to_array(spoken[0])
    assert np.abs(played).max() > 1000


@needs_models
def test_the_greeting_is_spoken_before_listening(monkeypatch, no_llm, tmp_path):
    mic = FakeMicrophone(quiet(2.0, 8))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    monkeypatch.setattr(audio, "play_wav", lambda wav_bytes, device=None: None)
    path = tmp_path / "events.jsonl"

    ChatApp(lang="de", greeting="Hallo, ich bin startklar.", events=str(path)).run()

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    events = events[events.index(next(e for e in events if not e.get("missing"))):]  # skip loading progress
    assert [e["state"] for e in events] == ["loading", "calibrating", "speaking", "listening"]
    assert events[2]["answer"] == "Hallo, ich bin startklar."
    assert mic.muted_for == 1
    assert no_llm.asked == []


@needs_models
@pytest.mark.parametrize("text, expected", [
    ("Stopp!", True),
    ("Roboter stopp", True),
    ("Ich habe eine Spinne im Topf gefunden.", False),
    ("Kannst du mir helfen?", False),
])
def test_the_stop_word_is_told_from_similar_words(text, expected):
    app = ChatApp(lang="de", stop_words="stopp, stop")
    app.recognizer.load()
    app.synthesizer.load()
    samples, rate = audio.wav_to_array(app.synthesizer.synthesize(text))
    mic = FakeMicrophone(np.concatenate([quiet(0.3), to_mic_rate(samples, rate), quiet(0.6)]))
    done = threading.Event()
    read = mic.read

    def read_until_empty(timeout=None):
        chunk = read()
        if not chunk:
            done.set()
        return chunk

    mic.read = read_until_empty
    app._watch_for_stop(mic, done)
    assert app._interrupted.is_set() is expected


@needs_models
def test_stop_cuts_the_answer_short(monkeypatch, no_llm, spoken_phrase, tmp_path):
    """After "stop" nothing more is spoken, the model is told to give up, and
    the robot is listening again."""
    mic = FakeMicrophone(np.concatenate([quiet(1.2, 1), spoken_phrase, quiet(2.0, 2)]))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    path = tmp_path / "events.jsonl"
    app = ChatApp(lang="de", show_partial=False, stop_words="stopp", events=str(path))
    monkeypatch.setattr(app, "_watch_for_stop", lambda mic, done: done.wait())
    cancelled = []
    no_llm.cancel = lambda: cancelled.append(True)
    spoken = []

    def play(wav_bytes, device=None, interrupted=None):
        spoken.append(wav_bytes)
        interrupted.set()

    monkeypatch.setattr(audio, "play_wav", play)
    app.run()

    states = [json.loads(line)["state"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert states[-4:] == ["thinking", "speaking", "stopped", "listening"]
    assert len(spoken) == 1 and cancelled == [True]


@needs_models
def test_stop_alone_is_not_a_question(monkeypatch, no_llm):
    monkeypatch.setattr("sys.stdin", io.StringIO("Stopp!\n"))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: FakeMicrophone(quiet(2.0, 9)))
    ChatApp(lang="de", typed_input=True, stop_words="stopp").run()
    assert no_llm.asked == []


def test_a_cancelled_answer_ends_early_and_is_not_remembered():
    responder = ScriptedResponder(["Erstens ist alles gut. ", "Zweitens ", "auch."])
    complete = responder._complete
    responder._complete = lambda text: (piece for piece in complete(text))
    stream = responder.stream("wie geht es dir")
    assert next(stream) == "Erstens ist alles gut."
    responder.cancel()
    list(stream)
    responder.reply("und sonst")
    assert [m["role"] for m in responder.prompts[1]] == ["system", "user"]


@needs_models
def test_typed_lines_join_the_conversation(monkeypatch, no_llm):
    monkeypatch.setattr("sys.stdin", io.StringIO("Wer bist du?\n\nUnd sonst?\n"))
    mic = FakeMicrophone(quiet(4.0, 7))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    spoken = []
    monkeypatch.setattr(audio, "play_wav", lambda wav_bytes, device=None: spoken.append(wav_bytes))

    ChatApp(lang="de", show_partial=False, typed_input=True).run()

    assert no_llm.asked == ["Wer bist du?", "Und sonst?"]
    assert len(spoken) == 2 * len(FakeResponder.answer)


@needs_models
def test_events_follow_the_turn(monkeypatch, no_llm, spoken_phrase, tmp_path):
    """What a display needs: the states in order, the question, every sentence."""
    mic = FakeMicrophone(np.concatenate([quiet(1.2, 1), spoken_phrase, quiet(2.0, 2)]))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    monkeypatch.setattr(audio, "play_wav", lambda wav_bytes, device=None: None)
    path = tmp_path / "events.jsonl"

    ChatApp(lang="de", show_partial=False, events=str(path)).run()

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    events = events[events.index(next(e for e in events if not e.get("missing"))):]  # skip loading progress
    assert [e["state"] for e in events] == [
        "loading", "calibrating", "listening", "hearing", "thinking",
        "speaking", "speaking", "listening",
    ]
    assert events[4]["heard"] == no_llm.asked[0]
    assert [e["answer"] for e in events if "answer" in e] == FakeResponder.answer


@needs_models
def test_microphone_stays_muted_for_the_whole_answer(monkeypatch, no_llm, spoken_phrase):
    """Muting once per sentence would reopen the mic between them, and the
    robot would hear the end of its own answer."""
    mic = FakeMicrophone(np.concatenate([quiet(1.2, 3), spoken_phrase, quiet(2.0, 4)]))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    muted_during_playback = []
    monkeypatch.setattr(
        audio, "play_wav",
        lambda wav_bytes, device=None: muted_during_playback.append(mic.muted_for),
    )

    ChatApp(lang="de", show_partial=False).run()

    assert muted_during_playback == [1, 1], "mic was not muted for the whole turn"


@needs_models
def test_a_failing_model_does_not_stop_the_robot(monkeypatch, no_llm, spoken_phrase):
    def explode(text):
        no_llm.asked.append(text)
        raise RuntimeError("out of context")
        yield  # pragma: no cover - makes this a generator

    no_llm.stream = explode
    mic = FakeMicrophone(np.concatenate([quiet(1.2, 5), spoken_phrase, quiet(2.0, 6)]))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
    spoken = []
    monkeypatch.setattr(audio, "play_wav", lambda wav_bytes, device=None: spoken.append(wav_bytes))

    assert ChatApp(lang="de", show_partial=False).run() == 0
    assert spoken == []


@needs_models
def test_a_command_never_reaches_the_model(monkeypatch, no_llm, tmp_path):
    robot = tmp_path / "robot.py"
    robot.write_text(
        "def handle(text, times):\n"
        "    assert times['recognized'] >= times['spoken']\n"
        "    if text == 'kaputt': raise RuntimeError('boom')\n"
        "    return (True, 'Licht ist an.') if 'licht' in text else None\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "COMMANDS", str(robot))
    monkeypatch.setattr("sys.stdin", io.StringIO("mach das licht an\nwie geht es\nkaputt\n"))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: FakeMicrophone(quiet(3.0, 9)))
    monkeypatch.setattr(audio, "play_wav", lambda wav_bytes, device=None: None)
    path = tmp_path / "events.jsonl"

    ChatApp(lang="de", typed_input=True, events=str(path)).run()

    assert no_llm.asked == ["wie geht es", "kaputt"]
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["ok"] for e in events if e["state"] == "command"] == [True]
    assert "Licht ist an." in [e.get("answer") for e in events]
    latency = [e["latency"] for e in events if "latency" in e][0]
    assert 0 <= latency["recognized"] <= latency["command"] <= latency["sound"]
