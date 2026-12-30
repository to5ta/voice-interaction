"""Example application: listen, wait for the pause, say it back.

This is the smallest complete round trip through the stack — microphone →
endpointer → Vosk → Piper → speaker — and doubles as the hardware smoke
test for a new robot: if echo works, every piece is wired up correctly."""

import collections
import concurrent.futures
import hashlib
import importlib.metadata
import os
import queue
import shlex
import subprocess
import sys
import threading
import time

from . import audio
from . import config as cfg
from . import models
from .events import Events
from .remote import Preview, Remote, Turn
from .sounds import SOUNDS, Sounds
from .stt import SpeechRecognizer
from .tts import Synthesizer
from .vad import Endpointer, Event

# Audio kept before the threshold is crossed, so the first syllable — which
# is what pushes the level over the threshold — still reaches the decoder.
PRE_ROLL_BLOCKS = 5

CALIBRATION_BLOCKS = 16  # ~1 s at 64 ms per block


def _engine(label: str, package: str) -> str:
    try:
        return f"{label} {importlib.metadata.version(package)}"
    except importlib.metadata.PackageNotFoundError:
        return label


class _Either:
    """Set as soon as one of two events is; setting it sets the first."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def is_set(self) -> bool:
        return self.first.is_set() or self.second.is_set()

    def set(self) -> None:
        self.first.set()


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
        remote: str = None,
        no_audio: bool = False,
        levels: bool = False,
    ):
        self.language = cfg.get_language(lang)
        self.input_device = input_device
        self.output_device = output_device
        self.show_partial = show_partial
        self.events = Events(events)
        self.typed_input = typed_input
        self.no_audio = no_audio or cfg.NO_AUDIO
        self.sounds = Sounds(0 if self.no_audio else cfg.SOUND_VOLUME, device=output_device)
        self._typed = queue.Queue()
        self.remote = Remote(remote) if remote else None
        self._turns = {}  # remote turns that are waiting or running, by name
        self._turn = None  # the remote turn being answered right now
        self._hold_until = 0.0  # the microphone is ignored until then, see remote.py
        self.greeting = greeting or cfg.GREETING
        words = (stop_words or cfg.STOP_WORDS or "").lower().replace(",", " ")
        self.stop_words = set(words.split())
        self._interrupted = threading.Event()
        self._mic_off = False  # switched off by hand, unlike the pauses while it speaks
        self._sound_off = threading.Event()
        self._preview = None  # a recording that is still being made
        self._echo_until = 0.0  # another program is playing an answer until then
        self._cut = _Either(self._interrupted, self._sound_off)
        self._audio_known = threading.Event()  # set once it is clear whether there is any
        self._audio_process = None
        self._loading_failed = threading.Event()
        if self.remote:
            self.remote.save_tones(self.sounds.wavs())
            self.sounds.on_change = self._tell_tone
        self._levels = [] if levels and not self.no_audio else None
        self._in_turn = False
        self._times = {}  # wall clock of each step of the current turn
        self.recognizer = SpeechRecognizer(lang=self.language.code)
        self.synthesizer = Synthesizer(lang=self.language.code, voice=voice)
        self.endpointer = Endpointer(threshold=threshold, silence_sec=silence_sec)

    def _load_steps(self) -> dict:
        """What has to be ready before the robot can listen, by name."""
        models.require_language(self.language.code, self.synthesizer.voice_name)
        return {"speech": self.recognizer.load, "voice": self.synthesizer.load}

    def _parts(self) -> dict:
        """Which engine and model does what, for a display's diagnostics."""
        return {"speech": {"engine": _engine("Vosk", "vosk"), "model": self.language.vosk_model},
                "voice": {"engine": _engine("Piper", "piper-tts"), "model": self.synthesizer.voice_name,
                          "effect": self.synthesizer.effect}}

    def _load(self) -> None:
        """Load everything at once and keep the listener informed meanwhile: a
        tone at the start, a spoken line, a knock while waiting, and a greeting
        for every part that is done."""
        started = time.monotonic()
        steps = self._load_steps()
        if cfg.AUDIO_SETUP and not self.no_audio:
            steps["audio"] = self._setup_audio
        else:
            self._audio_known.set()
        self.events.emit("loading", missing=sorted(steps), parts=self._parts(),
                         microphone=not self.no_audio)
        progress = queue.Queue()
        narrator = threading.Thread(target=self._narrate_loading, args=(progress,), daemon=True)
        narrator.start()
        try:
            self._run_steps(steps, started, progress)
        except BaseException:
            had_audio = self._audio_known.is_set()
            self._loading_failed.set()
            self._audio_known.set()
            progress.put(None)
            self.sounds.hush()
            narrator.join(timeout=5)
            if had_audio:
                self.sounds.play("error")
            raise
        progress.put(None)
        narrator.join()

    def _run_steps(self, steps: dict, started: float, progress: queue.Queue) -> None:
        pool = concurrent.futures.ThreadPoolExecutor(len(steps))
        try:
            running = {pool.submit(load): name for name, load in steps.items()}
            while running:
                done, _ = concurrent.futures.wait(
                    running, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    name = running.pop(future)
                    future.result()
                    print(f"{name} ready after {time.monotonic() - started:.1f}s")
                    self.events.emit("loading", missing=sorted(running.values()),
                                     **({"microphone": not self.no_audio} if name == "audio" else {}))
                    progress.put(name)
                    if name == "voice" and cfg.STARTUP_TEXT:
                        self._cache_speech(cfg.STARTUP_TEXT)
        except BaseException:
            self._loading_failed.set()  # before looking, the command may just be starting
            self._abort_loading()
            if self._audio_process:
                self._audio_process.terminate()
            raise
        finally:
            pool.shutdown()

    def _narrate_loading(self, progress: queue.Queue) -> None:
        """The audible side of loading, beside it so that nothing waits for a
        tone. Parts that finish together are still heard one after the other."""
        self._audio_known.wait()
        if self.no_audio or self._loading_failed.is_set():
            return
        self.sounds.play("boot")
        announcement = self._cached_speech(cfg.STARTUP_TEXT)
        # Pointless once everything is there.
        if announcement and None not in progress.queue and not self._sound_off.is_set():
            if self.remote:
                self.events.emit("loading", audio=self.remote.save(None, announcement))
            audio.play_wav(announcement, device=self.output_device, interrupted=self._sound_off)
        while not self._loading_failed.is_set():
            if progress.empty():
                self.sounds.start("waiting", loop=True)
            name = progress.get()
            if name is None:
                break
            if name != "audio":  # the boot tone has already said that
                self.sounds.play(f"part_{name}" if f"part_{name}" in SOUNDS else "part")
        self.sounds.hush()

    def _setup_audio(self) -> None:
        """Run the robot's own command that waits for its microphone and speaker."""
        self._audio_process = subprocess.Popen(
            shlex.split(cfg.AUDIO_SETUP), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            universal_newlines=True)
        if self._loading_failed.is_set():
            self._audio_process.terminate()
        output, _ = self._audio_process.communicate()
        if self._audio_process.returncode == 0:
            for line in output.splitlines():
                name, equals, value = line.partition("=")
                if equals and name.isidentifier():
                    os.environ[name] = value
        elif self._loading_failed.is_set():
            return
        elif self.typed_input:
            print("No microphone and speaker - questions only typed or from another program.")
            self.no_audio = True
            self.sounds = Sounds(0)
            self._levels = None
        else:
            raise RuntimeError("no microphone and speaker found")
        self._audio_known.set()

    def _abort_loading(self) -> None:
        """One part failed; tell the others not to keep waiting."""

    def _cache_path(self, text: str):
        key = f"{self.synthesizer.voice_name}|{self.synthesizer.effect}|{self.synthesizer.speed}|{text}".encode("utf-8")
        return cfg.CACHE_DIR / f"{hashlib.sha1(key).hexdigest()}.wav"

    def _cached_speech(self, text: str):
        path = self._cache_path(text or "")
        return path.read_bytes() if text and path.exists() else None

    def _cache_speech(self, text: str):
        """Render the line for the next start; returns it only when this start
        did not have it yet."""
        path = self._cache_path(text)
        if path.exists():
            return None
        wav_bytes = self.synthesizer.synthesize(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wav_bytes)
        return wav_bytes

    def _calibrate(self, mic) -> None:
        if self.no_audio:
            self.endpointer.threshold = float("inf")
            return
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

    def _latency(self) -> dict:
        """Seconds from the end of the request to each later step."""
        start = self._times.get("spoken")
        return {step: round(t - start, 2) for step, t in self._times.items() if step != "spoken"}

    def _handle_utterance(self, mic, text: str, spoken: float = None) -> None:
        now = time.time()
        self._times = {"spoken": spoken or now, "recognized": now}
        print(f"  heard   : {text}")
        self.events.emit("thinking", heard=text)

        if self._is_stop(text):  # nothing left to interrupt, and not a question
            self.sounds.play("stopped")
            self.events.emit("stopped")
            self.recognizer.reset()
            return

        # The robot must not hear itself: muting around the whole reply is
        # what stops the echo app from echoing its own echo forever. With stop
        # words the mic stays open, but only the stop listener gets the audio.
        self._interrupted.clear()
        # Given up while it was being recognized
        if self._turn.stopped if self._turn else self._held():
            self._interrupted.set()
        self.sounds.start("heard", "thinking", loop=True)
        done = threading.Event()
        watcher = None
        # Nobody at the robot interrupts a question that came from elsewhere.
        if self.stop_words and not self.no_audio and not self._turn:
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
            self.sounds.hush()
            done.set()
            if watcher:
                watcher.join()
            mic.unmute()  # also drops what was recorded meanwhile
            self.recognizer.reset()
        print(f"  latency : {self._latency()}")
        if self._interrupted.is_set():
            print("  stopped.")
            if not self._held():  # it would end up in the other program's recording
                self.sounds.play("stopped")
            self.events.emit("stopped")

    def _read_typed(self) -> None:
        for line in sys.stdin:
            text = line.strip()
            request = Remote.parse(text)
            if request and "turn" in request and not self.remote:
                request = None
            if request:
                self._remote_request(request)
            elif text and self._in_turn and self._is_stop(text):
                self._interrupted.set()
            elif text:
                self._typed.put(text)

    def _remote_request(self, request: dict) -> None:
        if "prompt" in request:
            pass  # nobody here to instruct, see ChatApp
        elif "mic" in request:
            self._mic_off = not request["mic"]
        elif "sound" in request:
            (self._sound_off.clear if request["sound"] else self._sound_off.set)()
            self.sounds.mute(not request["sound"])
        elif "hear" in request:
            self._hear(request["hear"])
        elif "echo" in request:
            now = time.monotonic()
            self._echo_until = min(max(self._echo_until, now) + request["echo"], now + 60) if request["echo"] else 0.0
        elif "hold" in request:
            shown = self._preview and self._preview.partial
            self._end_preview()
            self._hold_until = time.monotonic() + request["hold"]
            if shown and not request["hold"]:
                self.events.emit("listening")  # nothing comes of it
            if request["hold"]:
                self._give_up_everything()
        elif "stop" not in request:
            turn = Turn(request["turn"], None if request.get("wav") else str(request.get("text", "")))
            if request.get("wav") and request.get("heard"):
                turn.preview, self._preview = self._preview, None
            self._turns[turn.name] = turn
            self._typed.put(turn)
        elif request["stop"] is True:
            turn = self._turn
            if turn:
                turn.stopped = True
            if turn or self._in_turn:
                self._interrupted.set()
        else:
            turn = self._turns.get(str(request["stop"]))
            if turn:
                turn.stopped = True
                if self._turn is turn:
                    self._interrupted.set()

    def _held(self) -> bool:
        return time.monotonic() < self._hold_until

    def _tell_tone(self, names, loop) -> None:
        # After "listening" the microphone is open and would hear it from over there.
        if "listening" not in names:
            self.events.tone(names, loop)

    def _hear(self, piece: str) -> None:
        if self._held():
            if self._preview is None:
                self._preview = Preview(self.recognizer.recording(),
                                        lambda text: self.events.emit("hearing", partial=text))
            self._preview.hear(piece)

    def _end_preview(self) -> None:
        if self._preview:
            self._preview.cancel()
            self._preview = None

    def _echoing(self) -> bool:
        return time.monotonic() < self._echo_until + 0.5 if self._echo_until else False

    def _give_up_everything(self) -> None:
        """Whatever is running or waiting makes way for the question to come."""
        self._echo_until = 0.0
        for turn in list(self._turns.values()):
            turn.stopped = True  # stays in the queue, so that its end is reported
        for waiting in self._drain_typed():
            if isinstance(waiting, Turn):
                self._typed.put(waiting)
        self._interrupted.set()

    def _drain_typed(self) -> list:
        found = []
        while True:
            try:
                found.append(self._typed.get_nowait())
            except queue.Empty:
                return found

    def _next_typed(self):
        """The next question that did not come through the microphone, or None.
        During a hold only the one everybody is waiting for."""
        if not self._held():
            try:
                return self._typed.get_nowait()
            except queue.Empty:
                return None
        chosen = None
        for waiting in self._drain_typed():
            if chosen is None and isinstance(waiting, Turn) and waiting.text is None and not waiting.stopped:
                chosen = waiting
            else:
                self._typed.put(waiting)
        return chosen

    def _show_level(self, level: float) -> None:
        if self._levels is None:
            return
        self._levels.append(level)
        if len(self._levels) >= 4:  # a quarter of a second
            self.events.levels(self._levels, self.endpointer.threshold or 0)
            self._levels.clear()

    def _handle_remote(self, mic, turn: Turn) -> None:
        """Same as a spoken turn, but the robot's own speaker stays silent."""
        self._times = {}
        self._interrupted.clear()
        self._turn = turn
        self.sounds.silent = True
        result = "answered"
        try:
            text = turn.text
            if text is None:
                self.events.emit("hearing", turn=turn.name, partial=turn.preview.partial if turn.preview else "")
                recording = self.remote.recording(turn)
                text = turn.preview.text() if turn.preview else ""
                text = text or self.recognizer.transcribe(recording, cancelled=lambda: turn.stopped)
            if turn.stopped or self._is_stop(text):
                result = "stopped"
            elif not text:
                result = "not_understood"
            else:
                self._handle_utterance(mic, text, turn.received)
                if self._interrupted.is_set():
                    result = "stopped"
                elif not turn.sentences:  # e.g. the model could not be reached
                    result = "failed"
        except Exception as exc:  # a bad request must not end the conversation
            print(f"  remote  : failed: {exc}")
            result = "failed"
        finally:
            self._turn = None
            self._turns.pop(turn.name, None)
            self.sounds.silent = False
        latency = {"latency": self._latency()} if "sound" in self._times else {}
        self.events.emit("listening", turn=turn.name, result=result, **latency)

    def _is_stop(self, text: str) -> bool:
        words = [w.strip(".,!?") for w in text.lower().split()]
        return bool(words) and self.stop_words.issuperset(words)

    def _watch_for_stop(self, mic, done: threading.Event) -> None:
        """Runs beside the reply and listens for nothing but the stop words."""
        spotter = self.recognizer.keyword_spotter(
            self.stop_words, cfg.STOP_DECOYS.get(self.language.code, "").split())
        while not done.is_set() and not self._interrupted.is_set():
            chunk = mic.read(timeout=0.2)
            if chunk:
                self._show_level(0 if self._mic_off else audio.rms(chunk))
            if chunk and not self._mic_off and spotter.heard(chunk):
                self._interrupted.set()

    def _speak(self, text: str, keep: bool = False) -> None:
        """Say it; with `keep` the audio is stored for the next start."""
        self.events.emit("speaking", answer=text)
        silent = self._sound_off.is_set() and not self._turn
        if silent and not self.remote:
            self.sounds.hush()
            return  # only to be read
        started = time.monotonic()
        wav_bytes = (keep and (self._cached_speech(text) or self._cache_speech(text))
                     or self.synthesizer.synthesize(text))
        # Synthesis takes a moment on a Nano; "stop" may have come meanwhile.
        if self._interrupted.is_set():
            return
        print(f"  speaking ... ({time.monotonic() - started:.2f}s synthesis)")
        self.sounds.hush()
        if self._in_turn:
            self._times.setdefault("sound", time.time())
        if self._turn:
            self.events.emit("speaking", turn=self._turn.name,
                             audio=self.remote.save(self._turn, wav_bytes))
            return
        if self.remote:
            self.events.emit("speaking", audio=self.remote.save(None, wav_bytes))
        if self.no_audio or silent:
            pass
        elif self.stop_words or self.remote:
            audio.play_wav(wav_bytes, device=self.output_device, interrupted=self._cut)
        else:
            audio.play_wav(wav_bytes, device=self.output_device)

    def _greet(self, mic) -> None:
        mic.mute()
        try:
            self._speak(self.greeting, keep=True)
        finally:
            mic.unmute()

    def _signal(self, mic, name: str) -> None:
        if self.sounds.enabled:
            mic.mute()  # the tone must not count as speech
            self.sounds.play(name)
            mic.unmute()

    def _your_turn(self, mic) -> None:
        if not self._held():
            self._signal(mic, "listening")
        if "sound" in self._times:
            self.events.emit("listening", latency=self._latency())
        else:
            self.events.emit("listening")

    def run(self) -> int:
        if self.typed_input:
            threading.Thread(target=self._read_typed, daemon=True).start()
        self._load()

        with audio.NoMicrophone() if self.no_audio else audio.Microphone(device=self.input_device) as mic:
            self.events.emit("calibrating")
            self._calibrate(mic)
            self._signal(mic, "ready")
            if self.greeting and not self.no_audio:
                self._greet(mic)
            self._your_turn(mic)
            print(f"\nReady - speak {self.language.label}. "
                  f"A pause of {self.endpointer.silence_sec:.1f}s ends your turn. "
                  f"Stop with Ctrl+C.\n")

            pre_roll = collections.deque(maxlen=PRE_ROLL_BLOCKS)
            last_partial = ""
            hearing = False

            for chunk in mic.chunks():
                if self._mic_off or self._held() or self._echoing():
                    # Switched off, or the other program is recording or playing: drop
                    # what it hears, even a sentence that has already begun.
                    self.endpointer.reset()
                    pre_roll.clear()
                    if hearing:
                        hearing = False
                        self.recognizer.reset()
                        last_partial = ""
                        self.events.emit("listening")
                    event = Event.IDLE
                    self._show_level(0)
                else:
                    event = self.endpointer.update(chunk)
                    self._show_level(self.endpointer.last_level)

                if event is Event.IDLE:
                    pre_roll.append(chunk)
                    # Typed lines join the same conversation, between two
                    # spoken turns rather than in the middle of one.
                    typed = self._next_typed()
                    if typed is not None:
                        if isinstance(typed, Turn):
                            self._hold_until = 0.0
                            self._handle_remote(mic, typed)
                        else:
                            self._handle_utterance(mic, typed)
                            self._your_turn(mic)
                        pre_roll.clear()
                    continue

                if event is Event.SPEECH_START:
                    print("  listening ...")
                    hearing = True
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

                if event in (Event.TOO_SHORT, Event.ENDPOINT):
                    hearing = False

                if event is Event.TOO_SHORT:
                    self.recognizer.reset()
                    last_partial = ""
                    self.events.emit("listening")
                    continue

                if event is Event.ENDPOINT:
                    # The turn ended when the speaker did, not when the pause was over.
                    spoken = time.time() - self.endpointer.silence_sec
                    text = self.recognizer.final_text()
                    last_partial = ""
                    if text:
                        self._handle_utterance(mic, text, spoken)
                    else:
                        print("  (nothing understood)")
                        self._signal(mic, "not_understood")
                    self._your_turn(mic)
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
