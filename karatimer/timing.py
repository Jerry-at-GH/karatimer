import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

from karatimer.english import word_syllables
from karatimer.model import SAMPLE_RATE

START_LAG_MS = -10.0
WINDOW_S = 14.0
STEP_S = 10.0

KANA = {kana: (token, romaji) for token, (kana, romaji) in enumerate(zip(
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎー",
    [
        "a", "i", "u", "e", "o", "ka", "ki", "ku", "ke", "ko", "sa", "shi", "su", "se", "so", "ta", "chi",
        "tsu", "te", "to", "na", "ni", "nu", "ne", "no", "ha", "hi", "fu", "he", "ho", "ma", "mi", "mu", "me",
        "mo", "ya", "yu", "yo", "ra", "ri", "ru", "re", "ro", "wa", "o", "n", "ga", "gi", "gu", "ge", "go",
        "za", "ji", "zu", "ze", "zo", "da", "ji", "zu", "de", "do", "ba", "bi", "bu", "be", "bo", "pa", "pi",
        "pu", "pe", "po", "a", "i", "u", "e", "o", "t", "ya", "yu", "yo", "wa", "-",
    ], strict=True), 1)}
DIGRAPHS = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "しゃ": "sha", "しゅ": "shu", "しょ": "sho", "しぇ": "she", "じゃ": "ja", "じゅ": "ju",
    "じょ": "jo", "じぇ": "je", "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "ちぇ": "che",
    "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo", "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "びゃ": "bya", "びゅ": "byu", "びょ": "byo", "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo", "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "てぃ": "ti", "でぃ": "di",
    "とぅ": "tu", "どぅ": "du", "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
}
SYLLABLES = list(dict.fromkeys([romaji for _, romaji in KANA.values() if romaji != "-"] + list(DIGRAPHS.values())))
SYLLABLE_TOKENS = {romaji: token for token, romaji in enumerate(SYLLABLES, 1)}
LETTERS = sorted(set("".join(SYLLABLES)))
LETTER_TOKENS = {letter: token for token, letter in enumerate(LETTERS, 1)}
SOUNDS = "aiueont"
KANA_VOWELS = {token: SOUNDS.find(romaji[-1]) + 1 or -1 for token, romaji in KANA.values()}

JAPANESE = re.compile(r"[぀-ヿ一-鿿ｦ-ﾟ]")
SAME_SOUND = {
    "ゔ": "ぶ", "ゕ": "か", "ゖ": "け", "ゐ": "い", "ゑ": "え",
    "ヷ": "ば", "ヸ": "び", "ヹ": "べ", "ヺ": "ぼ",
}
VOICED = dict(zip("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ"))
UNVOICED = {v: k for k, v in VOICED.items()} | dict(zip("ぱぴぷぺぽ", "はひふへほ"))
MARKED = re.compile(r".[\u3099\u309aﾞﾟ゛゜]*", re.DOTALL)
MARK_TO_COMBINING = str.maketrans({"゛": "\u3099", "゜": "\u309a", "～": "〜"})
PIECES = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[^A-Za-z]+")
JA = "ja"
EN = "en"

POOL = ThreadPoolExecutor(max_workers=3)


class TooManySounds(ValueError):
    pass


class Unit(NamedTuple):
    line: int
    text: str
    language: str
    first: int
    end: int
    letters: str = ""
    syllable: int = 0
    vowel: int = 0


def hiragana(text):
    out, previous = [], ""
    for surface in MARKED.findall(text):
        normalized = unicodedata.normalize("NFKC", surface.translate(MARK_TO_COMBINING))
        found = []
        for character in normalized:
            if 0x30A1 <= ord(character) <= 0x30F6:
                character = chr(ord(character) - 0x60)
            if character in ("ゝ", "ヽ"):
                character = UNVOICED.get(previous, previous)
            elif character in ("ゞ", "ヾ"):
                character = VOICED.get(UNVOICED.get(previous, previous), previous)
            elif character == "〜":
                character = "ー" if previous else ""
            else:
                character = SAME_SOUND.get(character, character)
            if character in KANA:
                found.append((character, bool(previous)))
                previous = character
        if len(found) == 1:
            out.append((surface, *found[0]))
        else:
            out.extend((kana, kana, joined) for kana, joined in found)
        if not found and not surface.isspace():
            previous = ""
    return out


def japanese_units(line, text, first):
    kana = hiragana(text)
    tokens, units, vowel, paired = [], [], 0, False
    for index, (surface, character, joined) in enumerate(kana):
        token = KANA[character][0]
        vowel = KANA_VOWELS[token] if KANA_VOWELS[token] >= 0 else vowel if joined else 0
        pair = character + kana[index + 1][1] if index + 1 < len(kana) and kana[index + 1][2] else ""
        if paired:
            letters, paired = "", False
        elif pair in DIGRAPHS:
            letters, paired = DIGRAPHS[pair], True
        elif character == "ー":
            letters = SOUNDS[vowel - 1] if vowel else ""
        else:
            letters = KANA[character][1]
        syllable = 0 if character == "ー" else SYLLABLE_TOKENS.get(letters, 0)
        tokens.append((JA, token))
        units.append(Unit(line, surface, JA, first + index, first + index + 1, letters, syllable, vowel))
    return tokens, units


def tokenize(lines):
    tokens, units = [], []
    for line, text in enumerate(lines):
        text = (text or "").replace("’", "'").replace("‘", "'").replace("＇", "'")
        for piece in PIECES.findall(text):
            if piece and piece[0].isascii() and piece[0].isalpha():
                for syllable, phoneme_tokens in word_syllables(piece):
                    units.append(Unit(line, syllable, EN, len(tokens), len(tokens) + len(phoneme_tokens)))
                    tokens.extend((EN, token) for token in phoneme_tokens)
            elif JAPANESE.search(piece):
                piece_tokens, piece_units = japanese_units(line, piece, len(tokens))
                tokens.extend(piece_tokens)
                units.extend(piece_units)
    return tokens, units


def units(text):
    return [(unit.text, unit.language, unit.end - unit.first) for unit in tokenize([text])[1]]


def split_windows(audio):
    total = len(audio)
    frames = max(1, round((total * 1000.0 / SAMPLE_RATE) / 20.0))
    window_length, step = round(WINDOW_S * SAMPLE_RATE), round(STEP_S * SAMPLE_RATE)
    margin = round(((WINDOW_S - STEP_S) / 2.0) * 50.0)
    starts = list(range(0, max(1, total - window_length + 1), step))
    if starts[-1] + window_length < total:
        starts.append(total - window_length)
    windows = []
    for start in starts:
        window = audio[start:min(total, start + window_length)].astype(np.float32)
        peak = float(np.max(np.abs(window))) if len(window) else 0.0
        if peak > 0.95:
            window = window * (0.95 / peak)
        windows.append(window)
    return starts, windows, frames, margin


def stitch(starts, windows, frames, margin, batches, device):
    count = len(batches[0])
    sums = [torch.zeros((frames,) + batches[0][k].shape[2:], dtype=torch.float32, device=device) for k in range(count)]
    weight = torch.zeros(frames, dtype=torch.float32, device=device)
    index = 0
    for outputs in batches:
        for row in range(outputs[0].shape[0]):
            start, window = starts[index], windows[index]
            nominal = max(1, round((len(window) * 1000.0 / SAMPLE_RATE) / 20.0))
            length = min(outputs[0].shape[1], nominal)
            offset = round((start * 1000.0 / SAMPLE_RATE) / 20.0)
            trim = min(margin, nominal // 3)
            left = 0 if index == 0 else trim
            right = length if index == len(starts) - 1 else min(length, max(left + 1, nominal - trim))
            first, end = offset + left, min(frames, offset + right)
            if end > first:
                for k in range(count):
                    sums[k][first:end] += outputs[k][row, left:left + end - first].float()
                weight[first:end] += 1.0
            index += 1
    covered = weight > 0
    inverse = torch.where(covered, 1.0 / weight.clamp_min(1.0), torch.zeros_like(weight))
    for k in range(count):
        sums[k] = sums[k] * inverse.reshape((-1,) + (1,) * (sums[k].ndim - 1))
    if covered.any() and not covered[-1]:
        last = int(torch.nonzero(covered)[-1])
        for k in range(count):
            sums[k][last + 1:] = sums[k][last]
        covered[last + 1:] = True
    return sums, covered


def normalized(scores, covered):
    if not covered.all():
        scores[~covered] = -math.log(scores.shape[-1])
    return F.log_softmax(scores, dim=-1)


@torch.inference_mode()
def read(model, audio, japanese, english, batch):
    device = model.device
    starts, windows, frames, margin = split_windows(audio)
    window_length, total = round(WINDOW_S * SAMPLE_RATE), len(audio)

    song = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(device)
    pad = max(0, starts[-1] + window_length - total)
    if pad > 0:
        song = F.pad(song, (0, pad))
    first = torch.tensor(starts, device=device, dtype=torch.long)
    samples = song[first[:, None] + torch.arange(window_length, device=device, dtype=torch.long)[None, :]]
    lengths = torch.tensor([min(window_length, total - start) for start in starts], device=device, dtype=torch.long)
    valid = torch.arange(window_length, device=device)[None, :] < lengths[:, None]
    samples = samples * valid
    peak = samples.abs().amax(dim=1, keepdim=True)
    raw = samples * torch.where(peak > 0.95, 0.95 / peak.clamp_min(1e-7), torch.ones_like(peak))
    count = lengths.float()[:, None].clamp_min(1.0)
    mean = raw.sum(dim=1, keepdim=True) / count
    variance = ((raw - mean) * valid).pow(2).sum(dim=1, keepdim=True) / count
    scaled = ((raw - mean) / torch.sqrt(variance + 1e-7)) * valid

    letters, syllables, letter_phonemes, syllable_phonemes = [], [], [], []
    for first in range(0, len(windows), batch):
        end = min(len(windows), first + batch)
        batch_valid = valid[first:end].long()
        scores, voice, phonemes = model.letters(scaled[first:end], batch_valid, model.dtype, japanese, english)
        letters.append((scores, voice) if japanese else (voice,))
        letter_phonemes.append((phonemes,))
        scores, voice, phonemes = model.syllables(raw[first:end], batch_valid, model.dtype, japanese, english)
        syllables.append((scores, voice) if japanese else (voice,))
        syllable_phonemes.append((phonemes,))
    main = [model.main(windows[first:first + batch], device, model.dtype, english)
            for first in range(0, len(windows), batch)]

    def join(batches):
        return stitch(starts, windows, frames, margin, batches, device)

    (kana, main_voice, vowels, *main_phonemes), covered = join(main)
    if not covered.all():
        vowels[~covered, 0] = 1.0
    kana = normalized(kana, covered).cpu().numpy() if japanese else None
    phonemes = phonemes_by_reader = None
    if english:
        main_phonemes = normalized(main_phonemes[0], covered)
        (letter_phonemes,), covered = join(letter_phonemes)
        letter_phonemes = normalized(letter_phonemes, covered)
        (syllable_phonemes,), covered = join(syllable_phonemes)
        syllable_phonemes = normalized(syllable_phonemes, covered)
        if japanese:
            phonemes = F.log_softmax(0.25 * main_phonemes + 0.50 * letter_phonemes + 0.25 * syllable_phonemes, dim=-1)
        else:
            phonemes_by_reader = tuple(scores.cpu().numpy() for scores in (main_phonemes, letter_phonemes, syllable_phonemes))
    if japanese:
        (letters, letter_voice), covered = join(letters)
        letters = normalized(letters, covered).cpu().numpy()
        (syllables, syllable_voice), covered = join(syllables)
        syllables = normalized(syllables, covered).cpu().numpy()
    else:
        (letter_voice,), _ = join(letters)
        (syllable_voice,), _ = join(syllables)
        letters = syllables = None
    singing = torch.stack([main_voice[:, 0], letter_voice[:, 0], syllable_voice[:, 0]], dim=0)
    ending = torch.stack([main_voice[:, 1], letter_voice[:, 1], syllable_voice[:, 1]], dim=0)
    return {
        "kana": kana, "phonemes": None if phonemes is None else phonemes.cpu().numpy(),
        "letters": letters, "syllables": syllables, "phonemes_by_reader": phonemes_by_reader,
        "singing": torch.median(singing, dim=0).values.cpu().numpy(),
        "ending": torch.median(ending, dim=0).values.cpu().numpy(),
        "vowels": vowels.cpu().numpy(),
    }


def forced_align(scores, tokens):
    frames, count = scores.shape[0], len(tokens)
    if count == 0 or frames == 0:
        return []
    repeats = sum(1 for i in range(1, count) if tokens[i] == tokens[i - 1])
    if frames < count + repeats:
        return None
    path, _ = torchaudio.functional.forced_align(
        torch.from_numpy(np.ascontiguousarray(scores, dtype=np.float32)).unsqueeze(0),
        torch.tensor([tokens], dtype=torch.int32), blank=0,
    )
    path = path[0].numpy()
    spans, frame = [], 0
    for token in tokens:
        while frame < frames and path[frame] != token:
            frame += 1
        if frame >= frames:
            end = spans[-1][1] if spans else 0
            spans.append((end, min(end + 1, frames)))
            continue
        start = frame
        while frame < frames and path[frame] == token:
            frame += 1
        spans.append((start, frame))
    return spans


def trace(scores, tokens, singing):
    n = min(len(singing), scores.shape[0])
    quiet = np.where(singing[:n] < 0.15)[0]
    if len(quiet) > 0:
        scores = scores.copy()
        penalty = (-5.0 * (1.0 - singing[quiet] / 0.15)).astype(np.float32)
        scores[quiet] += penalty[:, None]
        scores[quiet, 0] -= penalty
    return forced_align(scores, tokens)


def trace_main(kana, phonemes, tokens, singing):
    if all(language == JA for language, _ in tokens):
        scores, targets = kana, [token for _, token in tokens]
    else:
        offset = kana.shape[1] - 1
        scores = np.concatenate([
            np.zeros((kana.shape[0], 1), dtype=np.float32), kana[:, 1:] - kana[:, :1], phonemes[:, 1:] - phonemes[:, :1],
        ], axis=1)
        targets = [(offset + token) if language == EN else token for language, token in tokens]
    return trace(scores, targets, singing)


def side_tokens(units):
    letter_tokens, letter_ranges, syllable_tokens, syllable_ranges = [], [], [], []
    for unit in units:
        first = len(letter_tokens)
        letter_tokens.extend(LETTER_TOKENS[letter] for letter in unit.letters)
        letter_ranges.append((first, len(letter_tokens)))
        first = len(syllable_tokens)
        if unit.syllable:
            syllable_tokens.append(unit.syllable)
        syllable_ranges.append((first, len(syllable_tokens)))
    return letter_tokens, letter_ranges, syllable_tokens, syllable_ranges


def fuse_japanese(main_unit_spans, letter_unit_spans, syllable_unit_spans, singing):
    count, frames = len(main_unit_spans), len(singing)
    starts = np.array([
        [span[0] * 20.0 + START_LAG_MS for span in main_unit_spans],
        [span[0] * 20.0 for span in letter_unit_spans],
        [span[0] * 20.0 + START_LAG_MS for span in syllable_unit_spans],
    ], dtype=np.float64)
    weights = np.array([0.35, 0.30, 0.35])
    out = np.zeros(count, dtype=np.float64)
    for i in range(count):
        s = starts[:, i]
        if max(abs(s[0] - s[1]), abs(s[0] - s[2])) > 350.0:
            if abs(s[0] - s[1]) <= 200.0:
                out[i] = 0.55 * s[0] + 0.45 * s[1]
                continue
            if abs(s[0] - s[2]) <= 200.0:
                out[i] = 0.50 * s[0] + 0.50 * s[2]
                continue
            frame = min(frames - 1, max(0, round(s[1] / 20.0)))
            if abs(s[1] - s[2]) <= 150.0 and singing[frame] > 0.40:
                out[i] = 0.45 * s[1] + 0.55 * s[2]
                continue
            out[i] = s[0]
            continue
        out[i] = agreed(s, weights)
    return monotonic(out)


def fuse_english(main_unit_spans, letter_unit_spans, syllable_unit_spans):
    count = len(main_unit_spans)
    starts = np.array([
        [span[0] * 20.0 for span in main_unit_spans],
        [span[0] * 20.0 for span in letter_unit_spans],
        [span[0] * 20.0 for span in syllable_unit_spans],
    ], dtype=np.float64)
    weights = np.array([0.25, 0.50, 0.25])
    out = np.zeros(count, dtype=np.float64)
    for i in range(count):
        s = starts[:, i]
        if max(abs(s[1] - s[0]), abs(s[1] - s[2])) > 350.0:
            if abs(s[1] - s[0]) <= 200.0:
                out[i] = 0.65 * s[1] + 0.35 * s[0]
            elif abs(s[1] - s[2]) <= 200.0:
                out[i] = 0.65 * s[1] + 0.35 * s[2]
            elif abs(s[0] - s[2]) <= 200.0:
                out[i] = 0.55 * s[0] + 0.45 * s[2]
            else:
                out[i] = s[0]
            continue
        out[i] = agreed(s, weights)
    return monotonic(out)


def agreed(s, weights):
    kept = weights * (np.abs(s - float(np.median(s))) <= 110.0)
    return float((kept * s).sum() / kept.sum())


def monotonic(out):
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + 10.0)
    return out


@cache
def sustain_head():
    weights = json.loads(Path(__file__).with_name("sustain.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        head = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 1))
    head.load_state_dict({name: torch.tensor(value, dtype=torch.float32) for name, value in weights.items()}, assign=True)
    return head.eval().requires_grad_(False)


def note_ends(features, units, starts, ends, duration):
    following = np.r_[starts[1:], duration]
    earliest = np.minimum(following, np.maximum(ends, starts + 10.0))
    counts = np.ceil(np.minimum(following - earliest, 8000.0) / 20.0).astype(int)
    owner = np.repeat(np.arange(len(units)), counts)
    if len(owner) == 0:
        return earliest
    step = np.arange(len(owner)) - (counts.cumsum() - counts)[owner]
    left = earliest[owner] + step * 20.0
    right = np.minimum(left + 20.0, following[owner])
    middle = (left + right) / 2.0

    singing, ending, vowels = features["singing"], features["ending"], features["vowels"]
    frames = (np.rint(middle / 20.0).astype(int)[:, None] + np.arange(-4, 4)).clip(0, len(singing) - 1)
    vowel = np.array([unit.vowel for unit in units])[owner, None]
    inputs = np.column_stack((
        np.array([unit.language == EN for unit in units])[owner],
        np.exp((starts[owner] - middle) / 200.0),
        np.exp((earliest[owner] - middle) / 100.0),
        np.exp((middle - following[owner]) / 100.0),
        singing[frames],
        ending[frames],
        1.0 - vowels[frames, 0],
        vowels[frames, vowel] * (vowel > 0),
    )).astype(np.float32)
    with torch.inference_mode():
        sustained = sustain_head()(torch.from_numpy(inputs)).squeeze(1).numpy() > 0
    failed = np.flatnonzero(~sustained)
    stop = np.full(len(units), len(owner))
    np.minimum.at(stop, owner[failed], failed)
    kept = np.arange(len(owner)) < stop[owner]
    np.maximum.at(earliest, owner[kept], right[kept])
    return earliest


def relax_english_ends(features, units, starts, ends, duration):
    long = [i for i, unit in enumerate(units) if unit.language == EN and ends[i] - starts[i] >= 600.0]
    if not long:
        return ends
    early = note_ends(features, units, starts, np.minimum(ends, starts + 20.0), duration)
    ends = ends.copy()
    singing = features["singing"]
    for i in long:
        first, last = math.ceil((starts[i] + 80.0) / 20.0), int(ends[i] / 20.0)
        activity = singing[first:last]
        if len(activity) < 5:
            continue
        quiet = np.flatnonzero(np.convolve(activity, np.ones(5) / 5.0, "valid") < 0.05)
        if len(quiet):
            gap = (first + quiet[0]) * 20.0
            proposed = max(early[i], gap - 100.0)
            if early[i] <= gap + 120.0 and ends[i] - proposed >= 600.0:
                ends[i] = proposed
    return ends


def decode(features, tokens, units, lines, duration):
    kana, phonemes = features["kana"], features["phonemes"]
    letters, syllables = features["letters"], features["syllables"]
    singing = features["singing"]

    kana_indices = [index for index, unit in enumerate(units) if unit.language == JA]
    starts_by_unit, ends_by_unit = {}, {}

    if kana_indices:
        letter_tokens, letter_ranges, syllable_tokens, syllable_ranges = side_tokens([units[index] for index in kana_indices])
        main_future = POOL.submit(trace_main, kana, phonemes, tokens, singing)
        letter_future = POOL.submit(trace, letters, letter_tokens, singing)
        syllable_future = POOL.submit(trace, syllables, syllable_tokens, singing)
        main_spans, letter_spans, syllable_spans = main_future.result(), letter_future.result(), syllable_future.result()
        if main_spans is None:
            raise TooManySounds("the lyrics have more sounds than the audio has room for")
        main_unit_spans = [main_spans[units[index].first] for index in kana_indices]
        letter_unit_spans = main_unit_spans if letter_spans is None else [
            (letter_spans[a][0], letter_spans[b - 1][1]) if b > a else main_unit_spans[k] for k, (a, b) in enumerate(letter_ranges)]
        syllable_unit_spans = main_unit_spans if syllable_spans is None else [
            (syllable_spans[a][0], syllable_spans[b - 1][1]) if b > a else main_unit_spans[k] for k, (a, b) in enumerate(syllable_ranges)]
        fused = fuse_japanese(main_unit_spans, letter_unit_spans, syllable_unit_spans, singing)
        starts_by_unit = {index: float(fused[k]) for k, index in enumerate(kana_indices)}
    else:
        targets = [token for _, token in tokens]
        futures = [POOL.submit(trace, scores, targets, singing) for scores in features["phonemes_by_reader"]]
        main_spans, letter_spans, syllable_spans = (future.result() for future in futures)
        if main_spans is None:
            raise TooManySounds("the lyrics have more sounds than the audio has room for")
        main_unit_spans = [(main_spans[unit.first][0], main_spans[unit.end - 1][1]) for unit in units]
        letter_unit_spans = [(letter_spans[unit.first][0], letter_spans[unit.end - 1][1]) for unit in units]
        syllable_unit_spans = [(syllable_spans[unit.first][0], syllable_spans[unit.end - 1][1]) for unit in units]
        fused = fuse_english(main_unit_spans, letter_unit_spans, syllable_unit_spans)
        for index in range(len(units)):
            starts_by_unit[index] = float(fused[index])
            ends_by_unit[index] = float(np.median([main_unit_spans[index][1], letter_unit_spans[index][1], syllable_unit_spans[index][1]])) * 20.0

    starts, ends = [], []
    for index, (_, _, language, first, end, *_) in enumerate(units):
        if index in starts_by_unit:
            start = max(0.0, min(duration - 1.0, starts_by_unit[index]))
            stop = max(start + 20.0, min(duration, ends_by_unit[index])) if language == EN else max(start + 1.0, min(duration, start + 20.0))
        else:
            start = max(0.0, min(duration - 1.0, main_spans[first][0] * 20.0))
            stop = max(start + 1.0, min(duration, main_spans[end - 1][1] * 20.0))
        starts.append(start)
        ends.append(stop)
    for i in range(1, len(units)):
        starts[i] = max(starts[i], min(duration - 1.0, starts[i - 1] + 10.0))
    starts, ends = np.array(starts), np.array(ends)
    ends = relax_english_ends(features, units, starts, ends, duration)
    ends = note_ends(features, units, starts, ends, duration)

    by_line = [[] for _ in lines]
    for (line, text, *_), start, end in zip(units, starts, ends):
        by_line[line].append({"text": text, "start_ms": round(float(start), 1), "end_ms": round(float(end), 1)})
    return by_line


def align(model, audio, lines, batch=32):
    if batch < 1:
        raise ValueError("batch must be positive")
    tokens, units = tokenize(lines)
    if not units:
        return [[] for _ in lines]
    japanese = any(unit.language == JA for unit in units)
    english = any(unit.language == EN for unit in units)
    features = read(model, audio, japanese, english, batch)
    return decode(features, tokens, units, lines, len(audio) * 1000.0 / SAMPLE_RATE)
