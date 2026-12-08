# karatimer

automatic karaoke timing for Japanese and English songs.

give karatimer a song and its lyrics, and it times every kana and English word from the original mix, with no vocal separation. it works best on Japanese; songs that mix in English or are entirely in English work too.

on the 20 Japanese songs of [lyric-auto-report](https://github.com/zet-wu/lyric-auto-report), with readings given, karatimer times 81.47% of syllables within 50 ms at both start and end, 92.55% within 100 ms and 96.71% within 200 ms.

questions are welcome at admin@j-23.top.

## try it online

the easiest way to try karatimer is the website, https://karatimer.j-23.top. no account needed; everyone shares a weekly limit on audio minutes.

## run it locally

this repository is only the timing step, as a Python library. cleaning up the lyrics and writing karaoke files are up to you.

requires Linux x86-64, an NVIDIA GPU with BF16 support (12 GB of memory recommended), a CUDA 13-compatible driver, uv, and ffmpeg to convert audio.

```bash
uv sync --frozen
uv run python -m unidic download
ffmpeg -i song.m4a -ac 1 -ar 16000 song.wav
```

```python
from karatimer import align

lines = align(["{運命|さ|だ|め}を、", "Don't stop"], "song.wav")
# [[("運命", [("さ", start_ms, end_ms), ("だ", ...), ("め", ...)]), ("を", [("お", ...)]), ("、", [])],
#  [("Don't", [("Don't", ...)]), (" ", []), ("stop", [("stop", ...)])]]
```

run it with `uv run python` from the repository root. the weights (2 GB) download on first use to `${XDG_CACHE_HOME:-~/.cache}/karatimer`; set `KARATIMER_MODEL_DIR` to change that.

- **lyrics**: one entry per sung line, in order. readings come from a dictionary; `{運命|さ|だ|め}` sets one by hand, and each part gets its own time. leave out singer names and backing vocals.
- **audio**: mono 16 kHz, in any format SoundFile reads, such as WAV.

## credits

the weights are modified versions of these models, whose notices are in [NOTICE](NOTICE):

- [sbintuitions/nest-ja-0.6b](https://huggingface.co/sbintuitions/nest-ja-0.6b) (MIT)
- [NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn](https://huggingface.co/NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn) (CC BY-NC-SA 4.0), from [facebook/mms-300m](https://huggingface.co/facebook/mms-300m) (CC BY-NC 4.0)
- [Xiantaidu/RomajiASR](https://github.com/Xiantaidu/RomajiASR) (Apache 2.0), from [prj-beatrice/japanese-hubert-base-phoneme-ctc](https://huggingface.co/prj-beatrice/japanese-hubert-base-phoneme-ctc) and [rinna/japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base) (Apache 2.0)

code and weights are licensed under [CC BY-NC-SA 4.0](LICENSE).
