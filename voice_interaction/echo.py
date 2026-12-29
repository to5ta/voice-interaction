"""Example application: listen, wait for the pause, say it back.

This is the smallest complete round trip through the stack — microphone →
endpointer → Vosk → Piper → speaker — and doubles as the hardware smoke
test for a new robot: if echo works, every piece is wired up correctly."""

import collections
import queue
import sys
import threading
import time

from . import audio
from . import config as cfg
from . import models
from .events import Events
from .stt import SpeechRecognizer
from .tts import Synthesizer
from .vad import Endpointer, Event

# Audio kept before the threshold is crossed, so the first syllable — which
# is what pushes the level over the threshold — still reaches the decoder.
PRE_ROLL_BLOCKS = 5

CALIBRATION_BLOCKS = 16  # ~1 s at 64 ms per block


class EchoApp:
    def __init__(
        self,
        lang: str = None,
        input_device=None,
        output_device=None,
        threshold: float = None,
        silence_sec: float = None,
        show_partial: bool = True,
        voice: str = None,
        events: str = None,
        typed_input: bool = False,
        greeting: str = None,
        stop_words: str = None,
    ):
        self.language = cfg.get_language(lang)
        self.input_device = input_device
        self.output_device = output_device
        self.show_partial = show_partial
        self.events = Events(events)
        self.typed_input = typed_input
        self._typed = queue.Queue()
        self.greeting = greeting or cfg.GREETING
        words = (stop_words or cfg.STOP_WORDS or "").lower().replace(",", " ")
        self.stop_words = set(words.split())
        self._interrupted = threading.Event()
        self._in_turn = False
        self.recognizer = SpeechRecognizer(lang=self.language.code)
        self.synthesizer = Synthesizer(lang=self.language.code, voice=voice)
        self.endpointer = Endpointer(threshold=threshold, silence_sec=silence_sec)

    def _load(self) -> None:
        models.require_language(self.language.code, self.synthesizer.voice_name)
        started = time.monotonic()
        self.recognizer.load()
        self.synthesizer.load()
        print(f"Models loaded in {time.monotonic() - started:.1f}s "
              f"(Vosk: {self.language.vosk_model}, Piper: {self.synthesizer.voice_name})")

    def _calibrate(self, mic) -> None:
        if self.endpointer.threshold is not None:
            print(f"Threshold: {self.endpointer.threshold:.0f} (fixed)")
            return
        print("Measuring background noise - please stay quiet ...", end="", flush=True)
        mic.drain()  # ignore the transient right after the stream opens
        chunks = [mic.read() for _ in range(CALIBRATION_BLOCKS)]
        threshold = self.endpointer.calibrate(chunks)
        print(f" done. Threshold: {threshold:.0f}")

    def _reply_parts(self, text: str):
        """What to say back, in pieces that are synthesized and played one
        after the other. This is the substitution point: echo says the text
        itself, ChatApp streams an LLM's answer sentence by sentence so
        playback can start before the answer is finished."""
        yield text

    def _handle_utterance(self, mic, text: str) -> None:
        print(f"  heard   : {text}")
        self.events.emit("thinking", heard=text)

        if self._is_stop(text):  # nothing left to interrupt, and not a question
            self.events.emit("stopped")
            self.recognizer.reset()
            return

        # The robot must not hear itself: muting around the whole reply is
        # what stops the echo app from echoing its own echo forever. With stop
        # words the mic stays open, but only the stop listener gets the audio.
        self._interrupted.clear()
        done = threading.Event()
        watcher = None
        if self.stop_words:
            mic.drain()
            watcher = threading.Thread(target=self._watch_for_stop, args=(mic, done), daemon=True)
            watcher.start()
        else:
            mic.mute()
        self._in_turn = True
        try:
            for part in self._reply_parts(text):
                # No break: _reply_parts notices too and winds itself down.
                if not self._interrupted.is_set():
                    self._speak(part)
        finally:
            self._in_turn = False
            done.set()
            if watcher:
                watcher.join()
            mic.unmute()  # also drops what was recorded meanwhile
            self.recognizer.reset()
        if self._interrupted.is_set():
            print("  stopped.")
            self.events.emit("stopped")

    def _read_typed(self) -> None:
        for line in sys.stdin:
            text = line.strip()
            if text and self._in_turn and self._is_stop(text):
                self._interrupted.set()
            elif text:
                self._typed.put(text)

    def _is_stop(self, text: str) -> bool:
        words = [w.strip(".,!?") for w in text.lower().split()]
        return bool(words) and self.stop_words.issuperset(words)

    def _watch_for_stop(self, mic, done: threading.Event) -> None:
        """Runs beside the reply and listens for nothing but the stop words."""
        spotter = self.recognizer.keyword_spotter(
            self.stop_words, cfg.STOP_DECOYS.get(self.language.code, "").split())
        while not done.is_set() and not self._interrupted.is_set():
            chunk = mic.read(timeout=0.2)
            if chunk and spotter.heard(chunk):
                self._interrupted.set()

    def _speak(self, text: str) -> None:
        self.events.emit("speaking", answer=text)
        started = time.monotonic()
        wav_bytes = self.synthesizer.synthesize(text)
        # Synthesis takes a moment on a Nano; "stop" may have come meanwhile.
        if self._interrupted.is_set():
            return
        print(f"  speaking ... ({time.monotonic() - started:.2f}s synthesis)")
        if self.stop_words:
            audio.play_wav(wav_bytes, device=self.output_device, interrupted=self._interrupted)
        else:
            audio.play_wav(wav_bytes, device=self.output_device)

    def _greet(self, mic) -> None:
        mic.mute()
        try:
            self._speak(self.greeting)
        finally:
            mic.unmute()

    def run(self) -> int:
        if self.typed_input:
            threading.Thread(target=self._read_typed, daemon=True).start()
        self.events.emit("loading")
        self._load()

        with audio.Microphone(device=self.input_device) as mic:
            self.events.emit("calibrating")
            self._calibrate(mic)
            if self.greeting:
                self._greet(mic)
            self.events.emit("listening")
            print(f"\nReady - speak {self.language.label}. "
                  f"A pause of {self.endpointer.silence_sec:.1f}s ends your turn. "
                  f"Stop with Ctrl+C.\n")

            pre_roll = collections.deque(maxlen=PRE_ROLL_BLOCKS)
            last_partial = ""

            for chunk in mic.chunks():
                event = self.endpointer.update(chunk)

                if event is Event.IDLE:
                    pre_roll.append(chunk)
                    # Typed lines join the same conversation, between two
                    # spoken turns rather than in the middle of one.
                    if not self._typed.empty():
                        self._handle_utterance(mic, self._typed.get())
                        pre_roll.clear()
                        self.events.emit("listening")
                    continue

                if event is Event.SPEECH_START:
                    print("  listening ...")
                    self.events.emit("hearing")
                    for buffered in pre_roll:
                        self.recognizer.accept(buffered)
                    pre_roll.clear()

                self.recognizer.accept(chunk)

                if event is Event.SPEECH and self.show_partial:
                    partial = self.recognizer.partial_text()
                    if partial and partial != last_partial:
                        print(f"  ... {partial}", end="\r", flush=True)
                        last_partial = partial
                        self.events.emit("hearing", partial=partial)

                if event is Event.TOO_SHORT:
                    self.recognizer.reset()
                    last_partial = ""
                    self.events.emit("listening")
                    continue

                if event is Event.ENDPOINT:
                    text = self.recognizer.final_text()
                    last_partial = ""
                    if text:
                        self._handle_utterance(mic, text)
                    else:
                        print("  (nothing understood)")
                    self.events.emit("listening")
                    print()

        return 0


def main(**kwargs) -> int:
    try:
        return EchoApp(**kwargs).run()
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
