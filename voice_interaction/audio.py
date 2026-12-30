"""Cross-platform microphone capture and playback via sounddevice/PortAudio.

The same code path works on Linux (ALSA), the Jetson's Ubuntu image and
Windows (WASAPI/MME) — only the device selection differs, which is why
devices can be named by substring rather than by index."""

import io
import queue
import time
import wave
from typing import Iterator, Optional, Union

import numpy as np

from . import config as cfg


def _sd():
    """Imported on first use, not before: PortAudio looks for devices when it is
    loaded, and right after booting they may not be there yet (AUDIO_SETUP)."""
    import sounddevice

    return sounddevice


def list_devices() -> str:
    return str(_sd().query_devices())


def resolve_device(device: Union[int, str, None], want_input: bool) -> Optional[int]:
    """Accept a device index, a case-insensitive name substring, or None.

    Name matching matters in practice: USB audio device indices shuffle
    across reboots and between Linux and Windows, names mostly don't."""
    if device is None or device == "":
        return None
    if isinstance(device, int) or str(device).isdigit():
        return int(device)

    needle = str(device).lower()
    for index, info in enumerate(_sd().query_devices()):
        channels = info["max_input_channels"] if want_input else info["max_output_channels"]
        if channels > 0 and needle in info["name"].lower():
            return index
    raise ValueError(f"No {'input' if want_input else 'output'} device matching '{device}'")


class Microphone:
    """Streams mono 16-bit PCM chunks from the default or selected mic.

    Supports muting: while the robot is speaking we drop captured audio so
    it does not transcribe its own voice and answer itself."""

    def __init__(self, device=None, sample_rate=None, block_size=None):
        self.device = resolve_device(device if device is not None else cfg.INPUT_DEVICE, want_input=True)
        self.sample_rate = sample_rate or cfg.SAMPLE_RATE
        self.block_size = block_size or cfg.BLOCK_SIZE
        self._queue: queue.Queue = queue.Queue()
        self._stream = None
        self._muted = False

    def _callback(self, indata, frames, time_info, status):
        if not self._muted:
            self._queue.put(bytes(indata))

    def __enter__(self):
        self._stream = _sd().RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            device=self.device,
            dtype="int16",
            channels=1,
            callback=self._callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *exc):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def mute(self) -> None:
        self._muted = True

    def unmute(self) -> None:
        """Unmuting drops whatever queued up meanwhile, so audio recorded
        during playback never reaches the recognizer."""
        self.drain()
        self._muted = False

    def drain(self) -> None:
        with self._queue.mutex:
            self._queue.queue.clear()

    def read(self, timeout: float = None) -> Optional[bytes]:
        """Block until the next chunk of captured audio is available, or
        return None once `timeout` seconds have passed without one."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def chunks(self) -> Iterator[bytes]:
        while True:
            yield self.read()


class NoMicrophone:
    """Silence at the pace of a real microphone, for a robot without a headset
    that is only talked to through another program."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def mute(self) -> None:
        pass

    unmute = drain = mute

    def read(self, timeout: float = None) -> bytes:
        time.sleep(cfg.BLOCK_SIZE / cfg.SAMPLE_RATE)
        return bytes(cfg.BLOCK_SIZE * 2)

    def chunks(self) -> Iterator[bytes]:
        while True:
            yield self.read()


def wav_to_array(wav_bytes: bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(frames, dtype=np.int16), sample_rate


def array_to_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


def play_wav(wav_bytes: bytes, device=None, interrupted=None) -> None:
    """Blocking playback — callers that must not transcribe their own output
    mute the microphone around this call.

    With a threading.Event as `interrupted`, setting it from any thread cuts
    the sound off within a fraction of a second."""
    samples, sample_rate = wav_to_array(wav_bytes)
    out_device = resolve_device(device if device is not None else cfg.OUTPUT_DEVICE, want_input=False)
    if interrupted is not None:
        play_samples([samples], sample_rate, device=device, interrupted=interrupted)
        return
    _sd().play(samples, samplerate=sample_rate, device=out_device)
    _sd().wait()


def play_samples(parts, sample_rate: int, device=None, loop: bool = False,
                 interrupted=None) -> None:
    """Play int16 arrays one after the other, the last one forever with
    loop=True. Setting the threading.Event `interrupted` ends it promptly."""
    out_device = resolve_device(device if device is not None else cfg.OUTPUT_DEVICE, want_input=False)
    block = sample_rate // 20
    parts = list(parts)
    # Only this thread touches the stream; the other one just sets the flag.
    # A fifth of a second of buffer: a Nano that is loading models misses more.
    with _sd().OutputStream(samplerate=sample_rate, device=out_device, latency=0.2,
                         channels=1, dtype="int16") as stream:
        while parts:
            samples = parts[0]
            for start in range(0, len(samples), block):
                if interrupted is not None and interrupted.is_set():
                    stream.abort()  # drop what is still buffered
                    return
                stream.write(samples[start:start + block])
            if len(parts) > 1 or not loop:
                parts.pop(0)


def rms(chunk: bytes) -> float:
    """Root-mean-square level of an int16 chunk, on the 0..32767 scale."""
    samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))
