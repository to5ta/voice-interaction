"""Tell another program what the robot is doing, one JSON object per line.

The console output is for people; a display, a face or an LED ring wants
states it does not have to parse out of prose. States, in order of a turn:
loading, calibrating, listening, hearing, thinking, speaking.

`heard` carries the transcript, `partial` the live one, `answer` a sentence
that is about to be spoken, `missing` what is still loading. The first event
also has `parts`: engine, version and model of everything involved, and
`microphone`: whether there is one. `turn`, `audio` and `result` belong to
questions from another program, see remote.py. `time` is the wall clock in
seconds, so latencies can be read off the log."""

import json
import threading
import time


class Events:
    def __init__(self, path: str = None):
        # Append mode so a plain file, a FIFO and /dev/fd/N all work.
        self._file = open(path, "a", encoding="utf-8") if path else None

        self._lock = threading.Lock()  # levels may come from another thread

    def levels(self, values, threshold: float) -> None:
        """How loud the microphone was, one RMS value per block. The only
        message without a state: nothing about the conversation has changed."""
        self._write({"levels": [round(v) for v in values], "threshold": round(threshold)})

    def tone(self, names, loop: bool) -> None:
        """Which signal tones start now, for a program that plays them too;
        no names: silence. Like levels, without a state."""
        self._write({"tone": list(names), "loop": loop})

    def emit(self, state: str, **fields) -> None:
        self._write({"state": state, "time": round(time.time(), 3), **fields})

    def _write(self, message: dict) -> None:
        with self._lock:
            if self._file is None:
                return
            try:
                self._file.write(json.dumps(message, ensure_ascii=False) + "\n")
                self._file.flush()
            except OSError:  # the display went away; the conversation goes on
                self._file = None
