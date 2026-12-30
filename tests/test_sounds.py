import os
import threading
import time

import numpy as np
import pytest

from voice_interaction import audio, sounds
from voice_interaction import config as cfg
from voice_interaction.echo import EchoApp
from voice_interaction.llm import Responder


@pytest.mark.parametrize("name", sorted(sounds.SOUNDS))
def test_every_sound_is_short_and_free_of_clicks(name):
    samples = sounds.render(name, volume=0.5)
    assert 0.03 < len(samples) / sounds.RATE < 3
    assert abs(int(samples[0])) < 200 and abs(int(samples[-1])) < 700
    assert np.abs(samples).max() <= 0.5 * 32767


def test_without_a_volume_nothing_is_played(monkeypatch):
    monkeypatch.setattr(audio, "play_samples", lambda *a, **k: pytest.fail("played"))
    sounds.Sounds(volume=0).play("ready")


def test_a_looped_sound_ends_on_hush(monkeypatch):
    ended = threading.Event()

    def play(parts, rate, device, loop, interrupted):
        assert loop and interrupted.wait(2)
        ended.set()

    monkeypatch.setattr(audio, "play_samples", play)
    player = sounds.Sounds(volume=0.3)
    player.start("heard", "thinking", loop=True)
    player.hush()
    assert ended.is_set()


def test_parts_load_side_by_side_and_the_startup_line_is_kept(monkeypatch, tmp_path):
    app = EchoApp(lang="de")
    both = threading.Barrier(2, timeout=5)  # breaks unless both load at the same time
    monkeypatch.setattr(app, "_load_steps", lambda: {"speech": both.wait, "voice": both.wait})
    monkeypatch.setattr(app.synthesizer, "synthesize", lambda text: b"wav:" + text.encode())
    monkeypatch.setattr(cfg, "STARTUP_TEXT", "Gleich bin ich so weit.")
    monkeypatch.setattr(cfg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(audio, "play_wav", lambda *a, **k: None)
    app._load()
    assert app._cached_speech("Gleich bin ich so weit.") == b"wav:Gleich bin ich so weit."


def test_a_failing_part_does_not_wait_for_the_server():
    from voice_interaction.chat import ChatApp

    app = ChatApp(lang="de", server_url="http://127.0.0.1:9")

    def broken():
        raise RuntimeError("no model")

    app._load_steps = lambda: {"voice": broken, "llm": lambda: app.responder.load(wait_sec=60)}
    started = time.monotonic()
    with pytest.raises(RuntimeError):
        app._load()
    assert time.monotonic() - started < 3


def test_old_exchanges_leave_the_prompt_in_blocks():
    """Dropping one exchange per turn would change the start of the prompt
    every time and cost the server its prompt cache."""
    responder = Responder(lang="de", history_turns=4)
    lengths = []
    for i in range(12):
        responder._remember({"role": "user", "content": str(i)},
                            {"role": "assistant", "content": str(i)})
        lengths.append(len(responder._history) // 2)
    assert max(lengths) == 4
    assert lengths == [1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3]


def test_every_part_greets_on_its_own_and_one_after_the_other(monkeypatch):
    app = EchoApp(lang="de")
    played = []
    app.sounds.play = lambda *names: played.extend(names)
    monkeypatch.setattr(app, "_load_steps", lambda: {n: lambda: None for n in ("speech", "voice", "llm", "camera")})
    app._load()
    assert played.pop(0) == "boot"
    assert sorted(played) == ["part", "part_llm", "part_speech", "part_voice"]


def test_waiting_knocks_every_one_to_one_and_a_half_seconds():
    for name in ("waiting", "thinking"):
        assert 1 <= len(sounds.render(name)) / sounds.RATE <= 1.5
        assert np.abs(sounds.render(name)).max() < 0.6 * np.abs(sounds.render("part_voice")).max()


def test_muting_ends_a_sound_and_keeps_new_ones_from_starting(monkeypatch):
    started = []

    def play(parts, rate, device, loop, interrupted):
        started.append(True)
        assert interrupted.wait(2)

    monkeypatch.setattr(audio, "play_samples", play)
    player = sounds.Sounds(volume=0.3)
    player.start("waiting", loop=True)
    player.mute(True)
    player.wait()
    player.start("ready")
    assert len(started) == 1
    player.mute(False)
    player.start("waiting", loop=True)
    player.hush()
    assert len(started) == 2


def _app_with_setup(monkeypatch, tmp_path, script, **kwargs):
    setup = tmp_path / "setup.sh"
    setup.write_text("#!/bin/sh\n" + script)
    setup.chmod(0o755)
    monkeypatch.setattr(cfg, "AUDIO_SETUP", str(setup))
    app = EchoApp(lang="de", **kwargs)
    app.said = []
    monkeypatch.setattr(app.events, "emit", lambda state, **fields: app.said.append(fields))
    return app


def test_models_load_while_the_audio_is_still_being_set_up(monkeypatch, tmp_path):
    ready = tmp_path / "ready"
    app = _app_with_setup(monkeypatch, tmp_path,
                          f"while [ ! -e {ready} ]; do sleep 0.05; done; echo VI_TEST_SINK=usb=1\n")
    monkeypatch.setenv("VI_TEST_SINK", "")
    played = []
    app.sounds.play = lambda *names: played.append((names, os.environ["VI_TEST_SINK"]))
    # The setup can only end after a model has been loaded.
    monkeypatch.setattr(app, "_load_steps", lambda: {"voice": ready.touch})
    app._load()
    assert played == [(("boot",), "usb=1"), (("part_voice",), "usb=1")], "no sound before the devices are known"
    assert [f["missing"] for f in app.said] == [["audio", "voice"], ["audio"], []]
    assert app.said[-1]["microphone"] is True


def test_without_audio_only_a_typed_conversation_goes_on(monkeypatch, tmp_path):
    app = _app_with_setup(monkeypatch, tmp_path, "exit 1\n", typed_input=True, levels=True)
    monkeypatch.setattr(app, "_load_steps", dict)
    app._load()
    assert app.no_audio and app._levels is None and app.said[-1]["microphone"] is False
    app = _app_with_setup(monkeypatch, tmp_path, "exit 1\n")
    monkeypatch.setattr(app, "_load_steps", dict)
    with pytest.raises(RuntimeError, match="no microphone"):
        app._load()


def test_a_failing_part_does_not_wait_for_the_audio(monkeypatch, tmp_path):
    app = _app_with_setup(monkeypatch, tmp_path, "exec sleep 60\n")
    monkeypatch.setattr(app, "_load_steps", lambda: {"voice": lambda: 1 / 0})
    started = time.monotonic()
    with pytest.raises(ZeroDivisionError):
        app._load()
    assert time.monotonic() - started < 5


def test_the_greeting_is_synthesized_only_once(monkeypatch, tmp_path):
    monkeypatch.setattr(audio, "play_wav", lambda wav, **_: said.append(wav))
    said, made = [], []

    class Voice:
        def synthesize(self, text):
            made.append(text)
            return text.encode()

    for _ in range(2):
        app = EchoApp(lang="de", greeting="Hallo!")
        monkeypatch.setattr(app, "_cache_path", lambda text: tmp_path / "cache" / text)
        app.synthesizer = Voice()
        app._greet(audio.NoMicrophone())
    assert said == [b"Hallo!"] * 2 and made == ["Hallo!"]
