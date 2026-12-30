"""Turns that come from another program instead of the microphone.

A front end, such as a web page, shares the running process this way: nothing is
loaded twice, and because its questions wait in the same queue as typed lines,
two conversations cannot mix. The other program starts this one with
`--stdin --events PATH --remote DIR` and writes one JSON object per line:

    {"turn": "a1", "text": "Who are you?"}   a typed question
    {"turn": "a1", "wav": true}              a spoken one, in DIR/a1.wav (16 kHz, mono, 16 bit)
    {"stop": "a1"}                           give up that turn, waiting or running
    {"stop": true}                           silence whatever is being said
    {"prompt": "You are ..."}                replace the system prompt from the next question on
                                             and forget the conversation; "" brings the usual
                                             one back. Works without --remote too
    {"hear": "<base64>"}                     the next piece of a recording that is still going
                                             on (raw samples), after a hold: shown as `partial`
    {"turn": "a1", "wav": true, "heard": true}   ... and its end. The pieces were complete, so
                                             the file is only needed if they gave no text
    {"hold": 20}                             somebody starts speaking into the other program:
                                             give up everything that runs or waits, and ignore
                                             the microphone for up to 20 s. Ends with the next
                                             spoken turn, which goes first, or with {"hold": 0}
    {"mic": false}, {"sound": false}         switch the robot's own microphone or speaker off,
                                             or on again with true; works without --remote too

    {"echo": 4.2}                            4.2 more seconds of an answer are being played over
                                             there: the microphone ignores them, so that the
                                             robot does not answer itself. {"echo": 0} ends it

The answer is not played here. Every sentence becomes a file in DIR, announced by
an event with `turn` and `audio` (the file name). The last event of a turn has
`turn` and `result`: answered, stopped, not_understood or failed. What the robot
says by itself or to somebody at its microphone is handed over too, without `turn`.
Its signal tones lie in DIR as tone-NAME.wav, and events with `tone` (names, one
after the other) and `loop` (repeat the last one) say when they sound."""

import base64
import json
import queue
import re
import threading
import time
import wave
from pathlib import Path

from . import config as cfg


MAX_HOLD_SEC = 30  # a front end that vanished must not leave the robot deaf


class Preview:
    """Recognizes a recording while it is still being made, in its own thread, so
    that neither the conversation nor the reader of requests waits for it."""

    def __init__(self, recording, show):
        self._recording, self._show = recording, show
        self._pieces = queue.Queue()
        self._cancelled = False
        self.partial = self._text = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def hear(self, piece: str) -> None:
        self._pieces.put(piece)

    def cancel(self) -> None:
        self._cancelled = True
        self._pieces.put(None)

    def text(self) -> str:
        """The whole transcript, once everything received has been recognized."""
        self._pieces.put(None)
        self._thread.join()
        return self._text

    def _run(self) -> None:
        try:
            while not self._cancelled:
                piece = self._pieces.get()
                if piece is None:
                    break
                text = self._recording.add(base64.b64decode(piece))
                if text != self.partial and not self._cancelled:
                    self.partial = text
                    self._show(text)
            if not self._cancelled:
                self._text = self._recording.text()
        except Exception as exc:  # there is still the complete recording
            print(f"  (no preview: {exc})")


class Turn:
    def __init__(self, name: str, text: str = None, preview: Preview = None):
        self.preview = preview  # has already heard the recording
        self.name = name
        self.text = text  # None: spoken, still to be recognized
        self.received = time.time()
        self.stopped = False
        self.sentences = 0


class Remote:
    def __init__(self, folder: str):
        self.folder = Path(folder)
        self._own = 0

    @staticmethod
    def parse(line: str):
        """The request in a line, or None for an ordinary typed line."""
        try:
            request = json.loads(line)
        except ValueError:
            return None
        if not isinstance(request, dict):
            return None
        if "stop" in request:
            return request
        for text in ("hear", "prompt"):
            if text in request:
                return request if isinstance(request[text], str) else None
        for switch in ("mic", "sound"):
            if switch in request:
                return request if isinstance(request[switch], bool) else None
        if "hold" in request or "echo" in request:
            seconds = request.get("hold", request.get("echo"))
            valid = isinstance(seconds, (int, float)) and 0 <= seconds <= MAX_HOLD_SEC
            return request if valid else None
        # The name becomes a file name, so it must not be able to be a path.
        if re.fullmatch(r"[A-Za-z0-9]{1,64}", str(request.get("turn", ""))):
            return request
        return None

    def save_tones(self, wavs: dict) -> None:
        for name, wav_bytes in wavs.items():
            (self.folder / f"tone-{name}.wav").write_bytes(wav_bytes)

    def recording(self, turn: Turn) -> bytes:
        """The samples of a spoken question; the file is used up by this."""
        path = self.folder / f"{turn.name}.wav"
        try:
            with wave.open(str(path), "rb") as wav_file:
                found = (wav_file.getframerate(), wav_file.getnchannels(), wav_file.getsampwidth())
                if found != (cfg.SAMPLE_RATE, 1, 2):
                    raise ValueError(f"expected {cfg.SAMPLE_RATE} Hz, mono, 16 bit, got {found}")
                return wav_file.readframes(wav_file.getnframes())
        finally:
            path.unlink(missing_ok=True)

    def save(self, turn: Turn, wav_bytes: bytes) -> str:
        """`turn` is None for what the robot says out loud itself."""
        if turn:
            turn.sentences += 1
            name = f"{turn.name}-{turn.sentences}.wav"
        else:
            self._own += 1
            name = f"robot-{self._own}.wav"
        (self.folder / name).write_bytes(wav_bytes)
        return name
