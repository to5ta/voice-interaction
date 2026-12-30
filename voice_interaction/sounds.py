"""Short signal tones, so a robot without a display still shows its state.

Everything is computed at startup from the note table below: no audio files,
no licences, and a new sound is one more line. The rule behind the melodies is
the one people already know: rising means go, falling means over, and
low and repeated means something is wrong."""

import threading

import numpy as np

from . import audio

RATE = 22050

# name -> (frequency in Hz, seconds, loudness 0..1, timbre) per note. Frequency 0
# is a rest; the timbre is "tone" unless given, see render().
SOUNDS = {
    "boot": ((392, .16, .8, "bell"), (523, .16, .8, "bell"), (784, .45, .8, "bell")),
    # A table tennis ball: looped while loading and while thinking.
    "waiting": ((0, .55, 0), (1150, .06, .3, "knock"), (0, .64, 0)),
    "thinking": ((0, .55, 0), (1150, .06, .3, "knock"), (0, .64, 0)),
    # One more part is ready. The same little greeting for each, on its own steps
    # of the scale: a family that can still be told apart.
    "part_speech": ((523, .13, .8, "bell"), (659, .13, .8, "bell"), (784, .45, .8, "bell")),
    "part_voice": ((587, .13, .8, "bell"), (784, .13, .8, "bell"), (988, .45, .8, "bell")),
    "part_llm": ((659, .13, .8, "bell"), (784, .13, .8, "bell"), (1047, .45, .8, "bell")),
    "part": ((587, .13, .8, "bell"), (880, .45, .8, "bell")),  # any other part
    "ready": ((523, .13, .8, "bell"), (659, .13, .8, "bell"), (784, .13, .8, "bell"), (1047, .70, .9, "bell")),
    "listening": ((660, .06, .6), (990, .09, .6)),        # your turn
    "heard": ((990, .06, .8),),                           # got it
    "tool": ((1319, .05, .8), (0, .03, 0), (1319, .05, .8), (1760, .09, .8)),
    "tool_failed": ((330, .12, .9), (247, .20, .9)),
    "not_understood": ((440, .10, .7), (415, .16, .7)),
    "stopped": ((784, .08, 1), (523, .08, 1), (330, .16, 1)),
    "error": ((196, .18, 1), (0, .08, 0), (196, .18, 1), (0, .08, 0), (196, .30, 1)),
}


def _note(frequency: float, seconds: float, timbre: str) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    wave = lambda factor: np.sin(2 * np.pi * frequency * factor * t)  # noqa: E731
    if timbre == "bell":  # struck, then ringing out; the high part fades first
        return 0.75 * wave(1) * np.exp(-t * 6) + 0.25 * wave(3) * np.exp(-t * 18)
    if timbre == "knock":  # hard and hollow, gone at once
        return (0.7 * wave(1) + 0.3 * wave(2.3)) * np.exp(-t * 90)
    # A little octave makes it audible on small speakers.
    return 0.8 * wave(1) + 0.2 * wave(2)


def render(name: str, volume: float = 0.3) -> np.ndarray:
    """The samples of one sound, soft at both ends of every note."""
    notes = []
    for frequency, seconds, loudness, *timbre in SOUNDS[name]:
        timbre = timbre[0] if timbre else "tone"
        t = np.arange(int(seconds * RATE)) / RATE
        # The fades keep every note from starting and ending with a click.
        attack = .001 if timbre == "knock" else .008
        fade = np.minimum(1, np.minimum(t / attack, (seconds - t) / .03))
        notes.append(_note(frequency, seconds, timbre) * np.clip(fade, 0, 1) * loudness)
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
        self._muted = False
        self.on_change = None  # called with (names, loop), also while nothing is played here
        self._looping = False

    @property
    def enabled(self) -> bool:
        return bool(self._samples) and not self.silent and not self._muted

    def start(self, *names: str, loop: bool = False) -> None:
        """Play the named sounds in a row without waiting; with loop=True the
        last one repeats until something else happens."""
        self.hush()
        if self._samples:
            self._looping = loop
            if self.on_change:
                self.on_change(names, loop)
        if not self.enabled:
            return
        self._hush = threading.Event()
        if self._muted:  # switched off just now, by another thread
            return
        self._thread = threading.Thread(
            target=self._run, args=(names, loop, self._hush), daemon=True)
        self._thread.start()

    def mute(self, muted: bool) -> None:
        """Switch all sounds off or on; may be called from any thread."""
        self._muted = muted
        if muted:
            self._hush.set()

    def play(self, *names: str) -> None:
        """Play the named sounds to their end."""
        self.start(*names)
        self.wait()

    def wait(self) -> None:
        """Let the current sound finish; only for sounds that do not loop."""
        if self._thread:
            self._thread.join()

    def wavs(self) -> dict:
        return {name: audio.array_to_wav(samples, RATE) for name, samples in self._samples.items()}

    def hush(self) -> None:
        if self._looping:
            self._looping = False
            if self.on_change:
                self.on_change((), False)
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
