"""Short signal tones, so a robot without a display still shows its state.

Everything is computed at startup from the note table below: no audio files,
no licences, and a new sound is one more line. The rule behind the melodies is
the one people already know: rising means go, falling means over, and
low and repeated means something is wrong."""

import threading

import numpy as np

from . import audio

RATE = 22050

# name -> (frequency in Hz, seconds, loudness 0..1) per note; frequency 0 is a rest.
SOUNDS = {
    "boot": ((392, .12, 1), (523, .12, 1), (659, .20, 1)),
    "waiting": ((440, .05, .35), (0, 2.45, 0)),           # looped while loading
    "checkpoint": ((880, .07, .7),),                      # one more part is ready
    "ready": ((523, .10, 1), (659, .10, 1), (784, .10, 1), (1047, .28, 1)),
    "listening": ((660, .06, .6), (990, .09, .6)),        # your turn
    "heard": ((990, .06, .8),),                           # got it
    "thinking": ((0, .55, 0), (330, .09, .4), (392, .09, .4), (0, .45, 0)),  # looped
    "tool": ((1319, .05, .8), (0, .03, 0), (1319, .05, .8), (1760, .09, .8)),
    "tool_failed": ((330, .12, .9), (247, .20, .9)),
    "not_understood": ((440, .10, .7), (415, .16, .7)),
    "stopped": ((784, .08, 1), (523, .08, 1), (330, .16, 1)),
    "error": ((196, .18, 1), (0, .08, 0), (196, .18, 1), (0, .08, 0), (196, .30, 1)),
}


def render(name: str, volume: float = 0.3) -> np.ndarray:
    """The samples of one sound, soft at both ends of every note."""
    notes = []
    for frequency, seconds, loudness in SOUNDS[name]:
        t = np.arange(int(seconds * RATE)) / RATE
        # A little octave makes it audible on small speakers; the fades keep
        # every note from starting and ending with a click.
        tone = 0.8 * np.sin(2 * np.pi * frequency * t) + 0.2 * np.sin(4 * np.pi * frequency * t)
        fade = np.minimum(1, np.minimum(t / .008, (seconds - t) / .03))
        notes.append(tone * np.clip(fade, 0, 1) * loudness)
    return (np.concatenate(notes) * volume * 32767).astype(np.int16)


class Sounds:
    """Plays them beside whatever else is going on.

    One background sound at a time: starting the next one, or calling hush(),
    ends the current one within a twentieth of a second."""

    def __init__(self, volume: float = 0.0, device=None):
        self.device = device
        self._samples = {name: render(name, volume) for name in SOUNDS} if volume > 0 else {}
        self._hush = threading.Event()
        self._thread = None
        self.silent = False  # set while the answer is not played here

    @property
    def enabled(self) -> bool:
        return bool(self._samples) and not self.silent

    def start(self, *names: str, loop: bool = False) -> None:
        """Play the named sounds in a row without waiting; with loop=True the
        last one repeats until something else happens."""
        self.hush()
        if not self.enabled:
            return
        self._hush = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(names, loop, self._hush), daemon=True)
        self._thread.start()

    def play(self, *names: str) -> None:
        """Play the named sounds to their end."""
        self.start(*names)
        self.wait()

    def wait(self) -> None:
        """Let the current sound finish; only for sounds that do not loop."""
        if self._thread:
            self._thread.join()

    def hush(self) -> None:
        self._hush.set()
        if self._thread:
            self._thread.join()
            self._thread = None

    def _run(self, names, loop, hush) -> None:
        try:
            audio.play_samples([self._samples[name] for name in names], RATE,
                               device=self.device, loop=loop, interrupted=hush)
        except Exception as exc:  # no tone is worth ending a conversation for
            print(f"  (signal tone failed: {exc})")
