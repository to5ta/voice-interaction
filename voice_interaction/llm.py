"""Answer generation with a small local LLM (llama.cpp, CPU only).

The point of `chat` is that the entire loop — hearing, thinking, speaking —
stays on the device, which caps how big the model may be: it has to fit next
to Vosk and Piper in a Nano's memory and answer at a speed a person will wait
for. That lands at half a billion parameters quantized to 4 bits (~470 MB),
with answers capped at a couple of sentences.

Generation is streamed and handed to the synthesizer **sentence by sentence**,
so the robot starts talking after the first sentence instead of after the last
one. On slow hardware that is the difference between a pause you notice and
one you don't.

llama-cpp-python is imported lazily: the speech stack must keep working — and
its tests keep running — on machines that never installed it."""

import json
import logging
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from typing import Iterable, Iterator, List, Optional

from . import config as cfg

_LOGGER = logging.getLogger(__name__)

# The CUDA wheels link against libcudart/libcublas but do not depend on the
# pip packages that ship them, so importing llama_cpp fails unless the caller
# exported LD_LIBRARY_PATH. Loading them by absolute path first resolves that
# for the rest of the process. Dependants before dependencies: libcublas needs
# libcublasLt, which the loader would not otherwise find.
_CUDA_LIBS = (
    ("cublas", ("libcublasLt.so.12", "libcublas.so.12")),
    ("cuda_runtime", ("libcudart.so.12",)),
)


def _preload_cuda_runtime() -> None:
    import ctypes
    import site
    from pathlib import Path

    roots = [*site.getsitepackages(), site.getusersitepackages()]
    for package, libraries in _CUDA_LIBS:
        for root in roots:
            lib_dir = Path(root) / "nvidia" / package / "lib"
            if not lib_dir.is_dir():
                continue
            for library in libraries:
                path = lib_dir / library
                if path.exists():
                    try:
                        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                    except OSError as exc:  # a CPU-only install needs none of this
                        _LOGGER.debug("could not preload %s: %s", path, exc)
            break

# Spoken, not written: no lists, no markdown, no emoji, and short — every
# token is CPU time on the robot and waiting time for the person in front of
# it. Small models follow short, concrete rules far better than long ones.
SYSTEM_PROMPTS = {
    "de": (
        "Du bist die Stimme eines kleinen Roboters. Antworte in höchstens zwei "
        "kurzen Sätzen auf Deutsch, in einfacher gesprochener Sprache. Keine "
        "Listen, keine Emojis, keine Formatierung, keine Bemerkungen über dich "
        "selbst. Wenn du etwas nicht weißt, sage das in einem Satz."
    ),
    "en": (
        "You are the voice of a small robot. Answer in at most two short "
        "sentences of plain spoken English. No lists, no emoji, no formatting, "
        "no remarks about yourself. If you do not know something, say so in one "
        "sentence."
    ),
}

# Sentence ends the synthesizer can be handed separately without the result
# sounding chopped.
_SENTENCE_ENDS = ".!?…"

# Below this a fragment is not worth its own synthesis call — it would only
# add a gap in the middle of something like "Ja. Gerne."
MIN_SENTENCE_CHARS = 12

# Characters Piper would read out or stumble over instead of pronouncing.
_DROP_CHARS = str.maketrans({c: None for c in "*_`#<>|~^[]{}"})


def clean_for_speech(text: str) -> str:
    """Strip what a TTS voice cannot say: markdown marks, emoji, line breaks.

    Small instruct models slip into bullet points and emoji whatever the system
    prompt says, so this is a guarantee rather than a fallback."""
    text = text.translate(_DROP_CHARS)
    # Category 'So' is "symbol, other" — where emoji and pictographs live.
    text = "".join(" " if unicodedata.category(ch) == "So" else ch for ch in text)
    return " ".join(text.split())


def _split_point(buffer: str, min_chars: int) -> Optional[int]:
    """Index just past the first sentence end in `buffer`, or None.

    A sentence end only counts when whitespace and then something that looks
    like a new sentence follow it. That keeps "3.5" and "z.B. heute" in one
    piece; the length floor keeps "Ja." from becoming its own synthesis call.
    A missed split costs a little streaming latency, a wrong one costs an
    audible gap mid-sentence — so the rule errs towards waiting."""
    for i, ch in enumerate(buffer):
        if ch not in _SENTENCE_ENDS:
            continue
        end = i + 1
        while end < len(buffer) and buffer[end] in _SENTENCE_ENDS:
            end += 1  # "?!" and "..." end the sentence once, not three times
        if end >= len(buffer):
            return None  # may still be growing — wait for the next token
        if not buffer[end].isspace():
            continue
        if end < min_chars:
            continue
        start = end
        while start < len(buffer) and buffer[start].isspace():
            start += 1
        if start >= len(buffer):
            return None
        if buffer[start].isupper() or buffer[start].isdigit():
            return end
    return None


def sentences(chunks: Iterable[str], min_chars: int = MIN_SENTENCE_CHARS) -> Iterator[str]:
    """Regroup a stream of model tokens into speakable sentences."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while True:
            cut = _split_point(buffer, min_chars)
            if cut is None:
                break
            head, buffer = buffer[:cut], buffer[cut:]
            spoken = clean_for_speech(head)
            if spoken:
                yield spoken
    rest = clean_for_speech(buffer)
    if rest:
        yield rest


class Responder:
    """One resident GGUF model that turns an utterance into a short answer."""

    def __init__(
        self,
        lang: str = None,
        model: str = None,
        n_threads: int = None,
        max_tokens: int = None,
        n_ctx: int = None,
        temperature: float = None,
        system_prompt: str = None,
        history_turns: int = None,
        gpu_layers: int = None,
        server_url: str = None,
    ):
        self.language = cfg.get_language(lang)
        self.model = cfg.get_llm_model(model)
        self.n_threads = n_threads or cfg.LLM_THREADS
        self.gpu_layers = cfg.LLM_GPU_LAYERS if gpu_layers is None else gpu_layers
        self.max_tokens = max_tokens or cfg.LLM_MAX_TOKENS
        self.n_ctx = n_ctx or cfg.LLM_CONTEXT
        self.temperature = cfg.LLM_TEMPERATURE if temperature is None else temperature
        self.system_prompt = (
            system_prompt
            or cfg.LLM_SYSTEM_PROMPT
            or SYSTEM_PROMPTS.get(self.language.code, SYSTEM_PROMPTS["en"])
        )
        turns = cfg.LLM_HISTORY_TURNS if history_turns is None else history_turns
        # Two messages per exchange: the question and the answer.
        self._max_messages = max(0, turns) * 2
        self._history: List[dict] = []
        self.last_token_count = 0
        self.server_url = (server_url or cfg.LLM_URL or "").rstrip("/") or None
        self._llm = None
        self._cancelled = threading.Event()

    def load(self, wait_sec: float = 0) -> None:
        """`wait_sec` applies to a server, which may still be loading its model."""
        if self.server_url:
            self._check_server(wait_sec)
            return
        path = cfg.llm_path(self.model)
        if not path.exists():
            raise FileNotFoundError(
                f"LLM not found: {path}\n"
                f"Run: python -m voice_interaction download --llm {self.model.name}"
            )
        _preload_cuda_runtime()
        try:
            import llama_cpp
            from llama_cpp import Llama
        except ImportError as exc:
            raise SystemExit(
                "The chat mode needs llama-cpp-python, which is not installed.\n"
                "Run: pip install -r requirements-llm.txt"
            ) from exc

        # Asking for offload from a CPU-only build fails silently otherwise:
        # it loads, it answers, it is simply as slow as before, and you spend
        # an evening looking for the wrong thing.
        if self.gpu_layers and not llama_cpp.llama_supports_gpu_offload():
            print(
                f"WARNING: --gpu-layers {self.gpu_layers} was requested, but this "
                "llama-cpp-python has no GPU support compiled in.\n"
                "         Running on the CPU. See the README on installing a CUDA build."
            )
            self.gpu_layers = 0

        self._llm = Llama(
            model_path=str(path),
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            # Zero by default: on a Nano the GPU belongs to the vision
            # pipeline, and a 0.5B model would not repay the contention. A
            # desktop card wants -1 (everything) and a bigger model.
            n_gpu_layers=self.gpu_layers,
            verbose=False,
        )
        _LOGGER.info(
            "Loaded LLM '%s' (%d threads, ctx %d, gpu layers %d)",
            self.model.name,
            self.n_threads,
            self.n_ctx,
            self.gpu_layers,
        )

    def cancel(self) -> None:
        """Abandon the running answer at the next token, from any thread."""
        self._cancelled.set()

    def reset(self) -> None:
        """Forget the conversation so far."""
        self._history.clear()

    def _messages(self, text: str) -> List[dict]:
        return [
            {"role": "system", "content": self.system_prompt},
            *self._history,
            {"role": "user", "content": text},
        ]

    def _check_server(self, wait_sec: float) -> None:
        """Fail at startup, not on the first question."""
        deadline = time.monotonic() + wait_sec
        while True:
            try:
                with urllib.request.urlopen(self.server_url + "/health", timeout=5):
                    return
            except OSError as exc:  # URLError and HTTPError (503 while loading) too
                if time.monotonic() >= deadline or self._cancelled.is_set():
                    raise SystemExit(f"No LLM server ready at {self.server_url}: {exc}") from exc
            time.sleep(0.5)

    def _complete_remote(self, text: str) -> Iterator[dict]:
        """Same chunks as llama-cpp-python, read from llama-server instead."""
        body = json.dumps({
            "messages": self._messages(text),
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        }).encode()
        request = urllib.request.Request(
            self.server_url + "/v1/chat/completions", body,
            {"Content-Type": "application/json"},
        )
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:  # what the server says when the context is full
                raise ValueError(exc.read().decode("utf-8", "replace")) from exc
            raise
        return self._read_events(response)

    @staticmethod
    def _read_events(response) -> Iterator[dict]:
        with response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                piece = json.loads(line[len("data: "):])
                if piece.get("choices"):
                    yield piece

    def _complete(self, text: str):
        if self.server_url:
            return self._complete_remote(text)
        assert self._llm is not None, "call load() first"
        return self._llm.create_chat_completion(
            messages=self._messages(text),
            stream=True,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=0.9,
            repeat_penalty=1.1,
        )

    def _tokens(self, text: str, collected: List[str]) -> Iterator[str]:
        try:
            stream = self._complete(text)
        except ValueError:
            # Context exhausted by a long conversation: drop the history and
            # answer the question on its own rather than die mid-dialogue.
            _LOGGER.warning("context window exceeded - dropping conversation history")
            self.reset()
            stream = self._complete(text)

        for piece in stream:
            if self._cancelled.is_set():
                stream.close()  # tells a server to stop generating, too
                return
            delta = piece["choices"][0].get("delta", {}).get("content")
            if delta:
                collected.append(delta)
                yield delta

    def stream(self, text: str) -> Iterator[str]:
        """Answer `text`, yielding whole sentences as they become available.

        The exchange is remembered only once the stream has been consumed to
        the end, so an interrupted answer leaves no half turn in the history."""
        self._cancelled.clear()
        collected: List[str] = []
        yield from sentences(self._tokens(text, collected))
        # llama.cpp streams one token per chunk, so this is the answer length
        # in tokens — enough to report tokens/s without a second tokenizer pass.
        self.last_token_count = len(collected)
        if self._cancelled.is_set():
            return
        answer = clean_for_speech("".join(collected))
        if answer:
            self._remember({"role": "user", "content": text},
                           {"role": "assistant", "content": answer})

    def _remember(self, *messages: dict) -> None:
        """Bounds the prompt. The oldest exchanges go in one block, not one per
        turn: a server reuses the part of the prompt that did not change, and
        dropping something at the front makes it read everything again."""
        self._history.extend(messages)
        if len(self._history) > self._max_messages:
            keep = self._max_messages // 4 * 2
            self._history = self._history[-keep:] if keep else []

    def reply(self, text: str) -> str:
        """The whole answer as one string, for the non-streaming callers."""
        return " ".join(self.stream(text))
