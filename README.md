# karatimer

automatic karaoke timing for Japanese and English songs.

give karatimer a song and its lyrics, and it times every kana and English syllable from the original mix, with no vocal separation. it works best on Japanese; songs that mix in English or are entirely in English work too.

on the 20 Japanese songs of [lyric-auto-report](https://github.com/zet-wu/lyric-auto-report), with readings given, karatimer times 82.13% of syllables within 50 ms at both start and end, 93.32% within 100 ms and 97.18% within 200 ms, and times a 5-minute song in about 2 seconds on an NVIDIA L4.

questions are welcome at admin@j-23.top.

## try it online

the easiest way to try karatimer is the website, https://karatimer.j-23.top. no account needed; everyone shares a weekly limit on audio minutes.

## run it locally

this repository is only the timing step, as a Python library. turning kanji into kana, cleaning up the lyrics and writing karaoke files are up to you.

requires Linux x86-64, an NVIDIA GPU with BF16 support and 16 GB of memory (see `batch` below), a CUDA 13-compatible driver, uv, and ffmpeg to convert audio.

```bash
uv sync --frozen
ffmpeg -i song.m4a -ac 1 -ar 16000 -f s16le song.pcm
```

```python
import numpy as np
import karatimer

model = karatimer.load()
audio = np.fromfile("song.pcm", "<i2").astype(np.float32) / 32768
lines = karatimer.align(model, audio, ["ぜったいに はなさない", "Don't stop forever"])
# [[{"text": "ぜ", "start_ms": 18720.0, "end_ms": 18900.0}, {"text": "っ", ...}, ...],
#  [{"text": "Don't", ...}, {"text": "stop", ...}, {"text": "fo", ...}, {"text": "re", ...}, {"text": "ver", ...}]]
```

run it with `uv run python` from the repository root. the weights download on first use to `${XDG_CACHE_HOME:-~/.cache}/karatimer`; set `KARATIMER_MODEL_DIR` to change that, or pass a file to `karatimer.load(path)`.

- **lyrics**: one entry per sung line, in order, in kana and English. kanji are not read: write them as they are sung, in kana (`君` as `きみ`); a dictionary such as UniDic, through fugashi, can suggest readings. everything else, such as punctuation and spaces, is ignored, so leave out singer names and backing vocals.
- **audio**: float32 samples, mono, 16 kHz.
- **result**: per line, every kana and every English syllable with its start and end in milliseconds.
- `karatimer.units(text)` lists the pieces a line will be timed in, `(text, language, sounds)`, with the language as a code (`ja`, `en`).
- **batch**: `karatimer.align(model, audio, lines, batch=32)`. 32 is the default and the recommended value; a 7.5-minute song then peaks at 12.5 GB of GPU memory. with less, pass a smaller batch: each step down saves roughly 0.3 GB, to about 2 GB for the model itself; a song then takes longer, and its times can differ slightly.

## credits

the weights are modified versions of these models, whose notices are in [NOTICE](NOTICE):

- [sbintuitions/nest-ja-0.6b](https://huggingface.co/sbintuitions/nest-ja-0.6b) (MIT)
- [NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn](https://huggingface.co/NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn) (CC BY-NC-SA 4.0), from [facebook/mms-300m](https://huggingface.co/facebook/mms-300m) (CC BY-NC 4.0)
- [Xiantaidu/RomajiASR](https://github.com/Xiantaidu/RomajiASR) (Apache 2.0), from [prj-beatrice/japanese-hubert-base-phoneme-ctc](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc) and [rinna/japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base) (Apache 2.0)

English pronunciations come from [the CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) (BSD 2-Clause).

code and weights are licensed under [CC BY-NC-SA 4.0](LICENSE).
