"""Playful robot voices, applied to what Piper has synthesized.

Plain numpy and a few milliseconds of work per sentence, because every effect
sits between the thought and the first sound. Clarity comes first: an effect
that hides the consonants makes a robot cute and useless."""

import numpy as np


def _pitch(x, rate, factor):
    """Higher and shorter by `factor`. The synthesizer speaks slower by the
    same amount, so what is left is a smaller speaker, not a hurried one."""
    return np.interp(np.arange(0, len(x) - 1, factor), np.arange(len(x)), x)


def _ring(x, rate, frequency, mix):
    """The classic metal voice: multiplied by a steady tone."""
    carrier = np.sin(2 * np.pi * frequency * np.arange(len(x)) / rate)
    return x * (1 - mix + mix * 1.4 * carrier)


def _tube(x, rate, milliseconds, mix):
    """A very short echo, heard as a tin body rather than as a room."""
    out = x.copy()
    for i in (1, 2, 3):
        delay = int(i * milliseconds * rate / 1000)
        out[delay:] += x[:len(x) - delay] * mix ** i
    return out


def _monotone(x, rate, frequency, mix):
    """Every frame restarts at the same phase, so the melody of the voice is
    replaced by one steady note while the vowels and consonants stay."""
    hop = int(rate / frequency)
    size = 512
    window = np.hanning(size)
    padded = np.concatenate([x, np.zeros(size + hop)])
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop] * window
    flat = np.fft.fftshift(np.fft.irfft(np.abs(np.fft.rfft(frames)), n=size), axes=1) * window
    out = np.zeros(len(padded) + size)
    for i, frame in enumerate(flat):
        out[i * hop:i * hop + size] += frame
    out = out[size // 2:size // 2 + len(x)]
    level = np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(out ** 2)) + 1e-9)
    return (1 - mix) * x + mix * out * level


def _crush(x, rate, steps, hold):
    """Few levels and a slow clock: an old toy with a tiny speech chip."""
    x = np.repeat(x[::hold], hold)[:len(x)]
    peak = np.abs(x).max() + 1e-9
    return np.round(x / peak * steps) / steps * peak


# name -> steps; "tempo" is how much faster than normal the voice speaks.
EFFECTS = {
    "toy": dict(tempo=1.08, pitch=1.16, steps=((_ring, 30, .25), (_crush, 60, 1))),
    "tin": dict(tempo=1.08, pitch=1.06, steps=((_ring, 55, .45), (_tube, 6, .45))),
    "monotone": dict(tempo=1.05, pitch=1.0, steps=((_monotone, 115, 1.0),)),
    "droid": dict(tempo=1.10, pitch=1.15, steps=((_monotone, 190, .75), (_tube, 4, .35))),
    "chip": dict(tempo=1.08, pitch=1.10, steps=((_monotone, 150, .35), (_crush, 40, 2))),
}


def length_scale(name: str) -> float:
    """What to ask of Piper so that the result has the intended tempo."""
    effect = EFFECTS[name]
    return effect["pitch"] / effect["tempo"]


def apply(name: str, samples: np.ndarray, rate: int) -> np.ndarray:
    effect = EFFECTS[name]
    x = samples.astype(np.float64)
    loudness = np.sqrt(np.mean(x ** 2)) + 1e-9
    if effect["pitch"] != 1:
        x = _pitch(x, rate, effect["pitch"])
    for step, *settings in effect["steps"]:
        x = step(x, rate, *settings)
    # Same loudness as before, but never clipped.
    gain = min(loudness / (np.sqrt(np.mean(x ** 2)) + 1e-9), 32000 / (np.abs(x).max() + 1e-9))
    return (x * gain).astype(np.int16)
