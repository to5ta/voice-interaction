"""Questions from another program: same loop and models, but the sound goes
into files instead of the robot's own speaker.

Run with: pytest
"""

import base64
import io
import json
import queue
import threading

import numpy as np
import pytest

from voice_interaction import audio
from voice_interaction import chat as chat_module
from voice_interaction import config as cfg
from voice_interaction.chat import ChatApp
from voice_interaction.remote import Remote
from voice_interaction.stt import SpeechRecognizer

from conftest import FakeMicrophone, needs_models, quiet, to_mic_rate
from test_chat import FakeResponder, no_llm  # noqa: F401 - a fixture


@pytest.mark.parametrize("line", ["Wer bist du?", "{kaputt", "[1]", "{}", '{"turn": "../x"}', '{"turn": ""}'])
def test_other_lines_are_not_requests(line):
    assert Remote.parse(line) is None


class Ended(Exception):
    pass


class Robot:
    """A running ChatApp without audio devices, driven through its protocol."""

    def __init__(self, monkeypatch, tmp_path):
        self.lines = queue.Queue()
        self.folder = tmp_path
        self.responder = FakeResponder()
        self.responder.cancel = lambda: None
        monkeypatch.setattr(chat_module, "Responder", lambda **kwargs: self.responder)
        monkeypatch.setattr(chat_module.models, "require_llm", lambda name=None: None)
        monkeypatch.setattr("sys.stdin", iter(self.lines.get, None))
        self.played = []
        monkeypatch.setattr(audio, "play_wav", lambda *args, **kwargs: self.played.append(args))
        monkeypatch.setattr(audio, "play_samples", lambda *args, **kwargs: self.played.append(args))
        self.app = ChatApp(lang="de", typed_input=True, remote=str(tmp_path), no_audio=True,
                           stop_words="stopp", greeting="Hallo!")
        self.events = queue.Queue()
        self.app.events.emit = self._emit
        self.closing = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.until("listening")

    def _emit(self, state, **fields):
        if self.closing:
            raise Ended
        self.events.put({"state": state, **fields})

    def _run(self):
        try:
            self.app.run()
        except Ended:
            pass

    def send(self, **request):
        self.lines.put(json.dumps(request) + "\n")

    def until(self, state=None, **fields):
        """All events up to the first one that matches."""
        seen = []
        while True:
            seen.append(self.events.get(timeout=30))
            if state in (None, seen[-1]["state"]) and all(seen[-1].get(k) == v for k, v in fields.items()):
                return seen

    def turn(self, name):
        events = []
        while not events or events[-1].get("turn") != name or "result" not in events[-1]:
            events += self.until("listening")
        return events

    def close(self):
        self.closing = True
        self.lines.put("ende\n")
        self.lines.put(None)
        self.thread.join(timeout=30)


@pytest.fixture
def robot(monkeypatch, tmp_path):
    robot = Robot(monkeypatch, tmp_path)
    yield robot
    robot.close()


@needs_models
def test_a_recording_goes_in_and_understandable_files_come_out(robot, spoken_phrase):
    (robot.folder / "a1.wav").write_bytes(audio.array_to_wav(spoken_phrase, cfg.SAMPLE_RATE))
    robot.send(turn="a1", wav=True)
    events = robot.turn("a1")

    assert events[-1]["result"] == "answered"
    assert events[-1]["latency"]["recognized"] <= events[-1]["latency"]["sound"]
    assert "roboter" in robot.responder.asked[0]
    files = [e["audio"] for e in events if "audio" in e]
    assert files == ["a1-1.wav", "a1-2.wav"]
    assert not (robot.folder / "a1.wav").exists(), "the recording must not be kept"
    assert robot.played == [], "the robot itself stays silent"

    recognizer = SpeechRecognizer(lang="de")
    recognizer.load()
    samples, rate = audio.wav_to_array((robot.folder / files[0]).read_bytes())
    assert "geht es gut" in recognizer.transcribe(to_mic_rate(samples, rate).tobytes())


@needs_models
def test_typed_remote_and_local_lines_are_answered_in_order(robot):
    robot.send(turn="a1", text="Wer bist du?")
    robot.lines.put("Von der Tastatur\n")
    robot.send(turn="a2", text="Und sonst?")
    robot.turn("a2")
    assert robot.responder.asked == ["Wer bist du?", "Von der Tastatur", "Und sonst?"]


@needs_models
def test_silence_and_broken_recordings_do_not_end_the_conversation(robot):
    (robot.folder / "a1.wav").write_bytes(audio.array_to_wav(quiet(1.0), cfg.SAMPLE_RATE))
    robot.send(turn="a1", wav=True)
    assert robot.turn("a1")[-1]["result"] == "not_understood"
    (robot.folder / "a2.wav").write_bytes(b"no wav at all")
    robot.send(turn="a2", wav=True)
    assert robot.turn("a2")[-1]["result"] == "failed"
    (robot.folder / "a3.wav").write_bytes(audio.array_to_wav(np.zeros(8000, np.int16), 8000))
    robot.send(turn="a3", wav=True)
    assert robot.turn("a3")[-1]["result"] == "failed"
    robot.send(turn="a4", text="Wer bist du?")
    assert robot.turn("a4")[-1]["result"] == "answered"


@needs_models
@pytest.mark.parametrize("stop", ["a1", True])
def test_stop_ends_the_running_answer(robot, stop):
    def stream(text):
        yield "Erster Satz."
        robot.send(stop=stop)
        assert robot.app._interrupted.wait(timeout=10)
        yield "Zweiter Satz."

    robot.responder.stream = stream
    robot.send(turn="a1", text="Wer bist du?")
    events = robot.turn("a1")
    assert events[-1]["result"] == "stopped"
    assert "Zweiter Satz." not in [e.get("answer") for e in events]


@needs_models
def test_stop_reaches_a_waiting_turn_but_no_other(robot):
    def stream(text):
        robot.responder.asked.append(text)
        robot.send(turn="a2", text="Zweite Frage")
        robot.send(stop="a2")
        while not (robot.app._turns.get("a2") and robot.app._turns["a2"].stopped):
            threading.Event().wait(0.01)
        yield "Fertig."

    robot.responder.stream = stream
    robot.send(turn="a1", text="Erste Frage")
    assert robot.turn("a1")[-1]["result"] == "answered"
    assert robot.turn("a2")[-1]["result"] == "stopped"
    assert robot.responder.asked == ["Erste Frage"]


@needs_models
def test_a_model_that_fails_is_reported(robot):
    def stream(text):
        raise RuntimeError("no server")
        yield  # pragma: no cover - makes this a generator

    robot.responder.stream = stream
    robot.send(turn="a1", text="Wer bist du?")
    assert robot.turn("a1")[-1]["result"] == "failed"


@needs_models
@pytest.mark.parametrize("stop_words", [None, "stopp"])
def test_the_headset_hears_nothing_of_a_remote_answer(monkeypatch, no_llm, tmp_path, stop_words):  # noqa: F811
    monkeypatch.setattr("sys.stdin", io.StringIO('{"turn": "a1", "text": "Wer bist du?"}\nUnd du?\n'))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: FakeMicrophone(quiet(3.0, 9)))
    monkeypatch.setattr(cfg, "SOUND_VOLUME", 0.1)
    path = tmp_path / "events.jsonl"
    during = []
    app = ChatApp(lang="de", typed_input=True, remote=str(tmp_path), stop_words=stop_words, events=str(path))
    if stop_words:  # it would use up the fake microphone
        monkeypatch.setattr(app, "_watch_for_stop", lambda mic, done: done.wait())
    for name in ("play_wav", "play_samples"):
        monkeypatch.setattr(audio, name, lambda *args, _name=name, **kwargs: during.append((_name, app._turn)))
    app.run()

    assert no_llm.asked == ["Wer bist du?", "Und du?"]
    assert [turn for _, turn in during if turn] == []
    assert [name for name, _ in during].count("play_wav") == len(FakeResponder.answer), "only the local answer"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["audio"] for e in events if "audio" in e] == ["a1-1.wav", "a1-2.wav", "robot-1.wav", "robot-2.wav"]


@pytest.mark.parametrize("seconds", [-1, 31, "5", None])
def test_a_hold_is_limited(seconds):
    assert Remote.parse(json.dumps({"hold": seconds})) is None


def test_the_microphone_is_ignored_while_the_other_program_records(monkeypatch):
    """Also a sentence that has begun is dropped, and afterwards it hears again."""
    monkeypatch.setattr(chat_module.models, "require_llm", lambda name=None: None)
    monkeypatch.setattr(chat_module, "Responder", lambda **kwargs: FakeResponder())
    app = ChatApp(lang="de", threshold=500, remote="unused", stop_words=None)
    loud, silent = (np.full(cfg.BLOCK_SIZE, level, np.int16).tobytes() for level in (8000, 0))
    states, heard, marks = [], [], {}

    class Recognizer:
        accept = staticmethod(heard.append)
        partial_text = staticmethod(lambda: "")
        final_text = staticmethod(lambda: "hallo")
        reset = staticmethod(heard.clear)

    class Mic(FakeMicrophone):
        def chunks(self):
            yield from [loud] * 10
            marks["before"] = list(states)
            app._remote_request({"hold": 20})
            yield from [loud] * 30 + [silent] * 60
            marks["held"], marks["kept"] = list(states), len(heard)
            app._remote_request({"hold": 0})
            yield from [loud] * 20 + [silent] * 60

    utterances = []
    app.recognizer = Recognizer
    app.events.emit = lambda state, **fields: states.append(state)
    monkeypatch.setattr(app, "_load", lambda: None)
    monkeypatch.setattr(app, "_calibrate", lambda mic: None)
    monkeypatch.setattr(app, "_signal", lambda *args: None)
    monkeypatch.setattr(app, "_your_turn", lambda mic: None)
    monkeypatch.setattr(app, "_handle_utterance", lambda mic, text, spoken=None: utterances.append(text))
    monkeypatch.setattr(audio, "Microphone", lambda device=None: Mic([]))
    app.run()

    assert marks["before"][-1] == "hearing"
    assert marks["held"][len(marks["before"]):] == ["listening"]
    assert marks["kept"] == 0
    assert utterances == ["hallo"]


@needs_models
def test_a_hold_gives_up_everything_and_the_spoken_question_goes_first(robot, spoken_phrase):
    (robot.folder / "b1.wav").write_bytes(audio.array_to_wav(spoken_phrase, cfg.SAMPLE_RATE))

    def stream(text):
        robot.responder.asked.append(text)
        if len(robot.responder.asked) == 1:
            robot.send(turn="a2", text="Zweite Frage")
            robot.lines.put("Von der Tastatur\n")
            robot.send(hold=20)
            assert robot.app._interrupted.wait(timeout=10)
            robot.send(turn="a3", text="Kam dazwischen")
            robot.send(turn="b1", wav=True)
        yield "Ein Satz."

    robot.responder.stream = stream
    robot.send(turn="a1", text="Erste Frage")
    events = robot.turn("a1") + robot.turn("b1")
    events += robot.turn("a3") if not any(e.get("turn") == "a3" and "result" in e for e in events) else []
    results = {e["turn"]: e["result"] for e in events if "result" in e}
    assert results == {"a1": "stopped", "b1": "answered", "a2": "stopped", "a3": "answered"}
    assert list(results)[1] == "b1", "nothing comes before the spoken question"
    assert len(robot.responder.asked) == 3 and "roboter" in robot.responder.asked[1]


@needs_models
def test_the_robots_sound_can_be_switched_off(monkeypatch, no_llm, tmp_path):  # noqa: F811
    monkeypatch.setattr("sys.stdin", io.StringIO('{"sound": false}\nWer bist du?\n'))
    monkeypatch.setattr(audio, "Microphone", lambda **kwargs: FakeMicrophone(quiet(3.0, 9)))
    monkeypatch.setattr(cfg, "SOUND_VOLUME", 0.1)
    played = []
    monkeypatch.setattr(audio, "play_wav", lambda *args, **kwargs: played.append(args))
    monkeypatch.setattr(audio, "play_samples", lambda *args, **kwargs: played.append(args))
    path = tmp_path / "events.jsonl"
    app = ChatApp(lang="de", typed_input=True, stop_words="stopp", greeting="Hallo!", events=str(path))
    monkeypatch.setattr(app, "_watch_for_stop", lambda mic, done: done.wait())
    app._remote_request({"sound": False})
    app.run()
    assert played == []
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["answer"] for e in events if "answer" in e] == ["Hallo!"] + FakeResponder.answer


@pytest.mark.parametrize("sound", [True, False])
def test_what_the_robot_says_itself_is_handed_over_too(monkeypatch, no_llm, tmp_path, sound):  # noqa: F811
    path, played = tmp_path / "events.jsonl", []
    app = ChatApp(lang="de", typed_input=True, events=str(path), remote=str(tmp_path), stop_words=None)
    monkeypatch.setattr(audio, "play_wav", lambda wav, **kwargs: played.append(wav))
    app.synthesizer = type("Voice", (), {"synthesize": staticmethod(str.encode)})
    app._remote_request({"sound": sound})
    app._speak("Hallo!")
    app._speak("Na?")
    assert played == ([b"Hallo!", b"Na?"] if sound else [])
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    files = [e["audio"] for e in events if "audio" in e]
    assert [(tmp_path / name).read_bytes() for name in files] == [b"Hallo!", b"Na?"]
    assert not any("turn" in e for e in events)


def test_the_microphone_ignores_what_the_other_program_plays(monkeypatch, no_llm, tmp_path):  # noqa: F811
    app = ChatApp(lang="de", remote=str(tmp_path), stop_words=None)
    now = [100.0]
    monkeypatch.setattr("voice_interaction.echo.time.monotonic", lambda: now[0])
    assert not app._echoing()
    app._remote_request(Remote.parse('{"echo": 3}'))
    app._remote_request(Remote.parse('{"echo": 2}'))  # the next sentence follows the first
    now[0] = 105.4
    assert app._echoing()
    now[0] = 105.6
    assert not app._echoing()
    app._remote_request({"echo": 20})
    app._remote_request({"echo": 0})
    assert not app._echoing()
    assert Remote.parse('{"echo": 31}') is None


@needs_models
def test_a_switched_off_microphone_hears_nothing_but_shows_it(monkeypatch, no_llm, spoken_phrase, tmp_path):  # noqa: F811
    levels = {}
    for off in (False, True):
        mic = FakeMicrophone(np.concatenate([quiet(1.2, 1), spoken_phrase, quiet(2.0, 2)]))
        monkeypatch.setattr(audio, "Microphone", lambda **kwargs: mic)
        monkeypatch.setattr(audio, "play_wav", lambda *args, **kwargs: None)
        path = tmp_path / f"events-{off}.jsonl"
        app = ChatApp(lang="de", events=str(path), levels=True)
        app._remote_request({"mic": not off})
        app.run()
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        levels[off] = [v for e in events for v in e.get("levels", [])]
        assert all(e["threshold"] >= 150 for e in events if "levels" in e)
    assert len(no_llm.asked) == 1, "only the first run may reach the model"
    assert max(levels[False]) > 1000 and set(levels[True]) == {0}


@needs_models
def test_words_appear_while_the_recording_is_still_being_made(robot, spoken_phrase):
    samples = spoken_phrase.tobytes() if hasattr(spoken_phrase, "tobytes") else spoken_phrase
    app = robot.app
    app._remote_request({"hold": 20})
    step, seen = 6400, []
    app.events.emit = lambda state, _emit=app.events.emit, **fields: (seen.append((state, fields)), _emit(state, **fields))
    for start in range(0, len(samples), step):
        app._remote_request(Remote.parse(json.dumps({"hear": base64.b64encode(samples[start:start + step]).decode()})))
    preview = app._preview
    text = preview.text()
    partials = [fields["partial"] for state, fields in seen if state == "hearing" and fields.get("partial")]
    assert len(partials) >= 2 and len(partials[0]) < len(partials[-1])
    assert set(partials[-1].split()) & set(text.split())
    app._remote_request({"hold": 0})  # given up: no words stay on the display
    assert app._preview is None and seen[-1][0] == "listening"


def test_signal_tones_are_reported_even_when_silent_here(monkeypatch, no_llm, tmp_path):  # noqa: F811
    monkeypatch.setattr(cfg, "SOUND_VOLUME", 0.2)
    path = tmp_path / "events.jsonl"
    app = ChatApp(lang="de", remote=str(tmp_path), events=str(path))
    app.sounds.silent = True  # the answer is for the other program
    app.sounds.start("heard", "thinking", loop=True)
    app.sounds.hush()
    app.sounds.hush()
    app.sounds.start("listening")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(e["tone"], e["loop"]) for e in events] == [(["heard", "thinking"], True), ([], False)]
    assert audio.wav_to_array((tmp_path / "tone-thinking.wav").read_bytes())[0].size


def test_the_system_prompt_can_be_replaced_and_restored(no_llm, tmp_path):  # noqa: F811
    app, forgotten = ChatApp(lang="de"), []
    usual = app.responder.system_prompt
    app.responder.reset = lambda: forgotten.append(True)
    app._remote_request(Remote.parse('{"prompt": "Du bist ein Pirat."}'))
    assert app.responder.system_prompt == "Du bist ein Pirat." and forgotten == [True]
    assert app._parts()["llm"]["prompt"] == usual, "a display must still know the usual one"
    app._remote_request(Remote.parse('{"prompt": " "}'))
    assert app.responder.system_prompt == usual
    assert Remote.parse('{"prompt": 5}') is None
