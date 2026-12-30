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
