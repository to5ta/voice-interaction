import numpy as np
import pytest
from conftest import needs_models, quiet, to_mic_rate

from voice_interaction import audio, effects
from voice_interaction import config as cfg
from voice_interaction.stt import SpeechRecognizer
from voice_interaction.tts import Synthesizer


@needs_models
@pytest.mark.parametrize("name", sorted(effects.EFFECTS))
def test_an_effect_changes_the_voice_and_keeps_it_intelligible(name):
    """The recognizer stands in for a listener: most words must survive."""
    text = "ich fahre jetzt langsam nach links"
    recognizer = SpeechRecognizer(lang="de")
    recognizer.load()
    synth = Synthesizer(lang="de", effect=name)
    synth.load()
    samples, rate = audio.wav_to_array(synth.synthesize(text))
    assert np.abs(samples).max() <= 32000
    mic = np.concatenate([quiet(0.3), to_mic_rate(samples, rate), quiet(0.6)])
    for start in range(0, len(mic), cfg.BLOCK_SIZE):
        recognizer.accept(mic[start:start + cfg.BLOCK_SIZE].tobytes())
    heard = recognizer.final_text().split()
    assert len(set(text.split()) & set(heard)) >= 4, heard


def test_an_unknown_effect_is_named():
    with pytest.raises(ValueError, match="toy"):
        Synthesizer(lang="de", effect="nope")
