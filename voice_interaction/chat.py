"""Example application: listen, think, answer out loud.

Same loop as `echo` — microphone, endpointer, Vosk, Piper, speaker — with a
small local LLM spliced into the one place echo hands the text straight back
to the synthesizer. Nothing leaves the device here either: the model is a
GGUF file on disk, run by llama.cpp on the CPU.

The answer is spoken sentence by sentence as it is generated. On a Nano that
matters more than anything else in this file: the robot starts talking after
the first sentence (about a second) instead of after the last one."""

import importlib.util
import os
import queue
import sys
import threading
import time

from . import config as cfg
from . import models
from .echo import EchoApp
from .llm import Responder


def _name(responder) -> str:
    """Behind a server the model is the server's business, not ours to claim."""
    return "" if responder.server_url else f"{responder.model.name}, "


def load_commands(path: str):
    """The `handle` function of a robot's own command file."""
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("robot_commands", os.path.expanduser(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.handle


def _where(responder) -> str:
    """Where the model actually ended up — the one thing you want in the log
    when the same command is fast on one machine and slow on another."""
    if responder.server_url:
        return f"server {responder.server_url}"
    if responder.gpu_layers:
        layers = "all layers" if responder.gpu_layers < 0 else f"{responder.gpu_layers} layers"
        return f"{layers} on the GPU"
    return f"{responder.n_threads} threads, CPU"


class ChatApp(EchoApp):
    def __init__(
        self,
        llm_model: str = None,
        max_tokens: int = None,
        system_prompt: str = None,
        history_turns: int = None,
        n_threads: int = None,
        gpu_layers: int = None,
        server_url: str = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.commands = load_commands(cfg.COMMANDS)
        self.responder = Responder(
            lang=self.language.code,
            model=llm_model,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            history_turns=history_turns,
            n_threads=n_threads,
            gpu_layers=gpu_layers,
            server_url=server_url,
        )
        self._usual_prompt = self.responder.system_prompt

    def _remote_request(self, request: dict) -> None:
        if "prompt" in request:
            self.responder.system_prompt = request["prompt"].strip() or self._usual_prompt
            self.responder.reset()  # earlier answers would keep up the old manner
        else:
            super()._remote_request(request)

    def _load_steps(self) -> dict:
        if not self.responder.server_url:
            models.require_llm(self.responder.model.name)
        return {**super()._load_steps(), "llm": self._load_llm}

    def _parts(self) -> dict:
        parts = super()._parts()
        parts["llm"] = {"prompt": self._usual_prompt}
        if self.commands is not None:
            parts["commands"] = {"engine": cfg.COMMANDS}
        return parts

    def _abort_loading(self) -> None:
        self.responder.cancel()  # it may be waiting for a server

    def _load_llm(self) -> None:
        started = time.monotonic()
        self.responder.load(wait_sec=cfg.LLM_WAIT_SEC)
        print(f"LLM ready in {time.monotonic() - started:.1f}s "
              f"({_name(self.responder)}{_where(self.responder)}, "
              f"max {self.responder.max_tokens} tokens)")

    def _run_command(self, text: str):
        """The sentence that answers a robot command, or None for small talk."""
        if self.commands is None:
            return None
        try:
            result = self.commands(text, dict(self._times))
        except Exception as exc:  # a broken command must not end the conversation
            print(f"  command : failed: {exc}")
            self.sounds.play("error")
            return None
        if result is None:
            return None
        ok, sentence = result
        self._times["command"] = time.time()
        print(f"  command : {'done' if ok else 'refused'}: {sentence}")
        self.events.emit("command", ok=ok)
        self.sounds.play("tool" if ok else "tool_failed")
        return sentence

    def _reply_parts(self, text: str):
        """Yield the answer sentence by sentence as the model produces it.

        Generation runs in its own thread, so the next sentence is being
        decoded while the current one is still being spoken. That overlap is
        most of the reason a 3 tokens/s machine does not feel like one — only
        the first sentence is ever actually waited for."""
        command = self._run_command(text)
        if command is not None:
            yield command
            return
        sentences = queue.Queue()

        def generate():
            try:
                for sentence in self.responder.stream(text):
                    sentences.put(sentence)
            except Exception as exc:  # one bad answer must not end the loop
                sentences.put(exc)
            finally:
                sentences.put(None)

        worker = threading.Thread(target=generate, daemon=True)
        worker.start()

        started = time.monotonic()
        answered = False
        while True:
            try:
                item = sentences.get(timeout=0.1)
            except queue.Empty:
                if self._interrupted.is_set():
                    break
                continue
            if item is None:
                break
            if isinstance(item, Exception):
                print(f"  answer  : (generation failed: {item})")
                self.sounds.play("error")
                return
            if not answered:
                print(f"  thinking: {time.monotonic() - started:.1f}s to the first sentence")
                answered = True
            print(f"  answer  : {item}")
            yield item
            if self._interrupted.is_set():
                break
        if self._interrupted.is_set():
            # One model, one answer at a time: let the abandoned one wind down
            # before the next question can start another.
            self.responder.cancel()
            worker.join(timeout=10)
        elif not answered:
            print("  answer  : (the model said nothing)")


def main(**kwargs) -> int:
    try:
        return ChatApp(**kwargs).run()
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


def ask(text: str, lang: str = None, llm_model: str = None, max_tokens: int = None,
        system_prompt: str = None, n_threads: int = None, gpu_layers: int = None,
        speak: bool = False, output_device=None, voice: str = None,
        server_url: str = None) -> int:
    """One question, one answer — no microphone involved.

    The way to check the chat mode over SSH on a headless robot, the fastest
    way to see what a given model does with a prompt, and — because it prints
    tokens per second — the way to compare models and machines."""
    responder = Responder(lang=lang, model=llm_model, max_tokens=max_tokens,
                          system_prompt=system_prompt, n_threads=n_threads,
                          gpu_layers=gpu_layers, server_url=server_url)
    if not responder.server_url:
        models.require_llm(responder.model.name)
    started = time.monotonic()
    responder.load()
    print(f"LLM ready in {time.monotonic() - started:.1f}s "
          f"({_name(responder)}{_where(responder)})")

    synthesizer = None
    if speak:
        from .tts import Synthesizer

        models.require_language(cfg.get_language(lang).code, voice)
        synthesizer = Synthesizer(lang=cfg.get_language(lang).code, voice=voice)
        synthesizer.load()

    print(f"\n> {text}")
    started = time.monotonic()
    first_sec = None
    for sentence in responder.stream(text):
        if first_sec is None:
            first_sec = time.monotonic() - started
        print(sentence)
        if synthesizer is not None:
            synthesizer.speak(sentence, device=output_device)

    total = time.monotonic() - started
    if first_sec is None:
        print("(the model said nothing)")
        return 1
    tokens = responder.last_token_count
    print(f"\n{first_sec:.1f}s to the first sentence, {total:.1f}s in total "
          f"({tokens} tokens, {tokens / total:.1f} tok/s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
