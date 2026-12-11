import math
import re
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torchaudio
from torch.nn import functional as F

from karatimer.english import PHONEME_VOWELS, word_syllables
from karatimer.model import SAMPLE_RATE

START_LAG_MS = -10.0
END_LAG_MS = 20.0
WINDOW_S = 14.0
STEP_S = 10.0
BATCH = 32

# kana token ids (0 is blank), with the romaji the letter reader spells them in
KANA = {kana: (index, romaji) for index, (kana, romaji) in enumerate(zip(
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎー",
    "a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho ma mi mu me mo "
    "ya yu yo ra ri ru re ro wa o n ga gi gu ge go za ji zu ze zo da ji zu de do ba bi bu be bo pa pi pu pe po "
    "a i u e o t ya yu yo - -".split(), strict=True), 1)}
KANA_TEXT = {index: kana for kana, (index, _) in KANA.items()}
# the syllable reader's token for each kana, in the order above (0: none)
SYLLABLES = [
    5, 57, 136, 31, 93, 65, 67, 69, 66, 68, 115, 120, 125, 116, 124, 127, 20, 132, 128, 130, 84, 86, 88, 85,
    87, 49, 51, 37, 50, 52, 75, 77, 79, 76, 78, 150, 154, 153, 105, 107, 109, 106, 108, 144, 93, 4, 40, 42,
    44, 41, 43, 156, 61, 160, 157, 159, 25, 61, 160, 26, 28, 7, 9, 11, 8, 10, 95, 97, 99, 96, 98, 5, 57, 136,
    31, 93, 23, 150, 154, 153, 0, 0,
]
LETTERS = {letter: index for index, letter in enumerate("abcdefghijklmnopqrstuvwxyz", 1)}
LETTERS_BLANK = 29
# vowel class of each kana: 1-5 a i u e o, 6 ん, 7 っ, -1 the previous vowel (ー); 0 none
VOWEL_ROWS = {
    1: "あかさたなはまやらわがざだばぱぁゃ",
    2: "いきしちにひみりぎじぢびぴぃ",
    3: "うくすつぬふむゆるぐずづぶぷぅゅ",
    4: "えけせてねへめれげぜでべぺぇ",
    5: "おこそとのほもよろをごぞどぼぽぉょ",
    6: "ん",
    7: "っ",
}
KANA_VOWELS = {KANA[kana][0]: vowel for vowel, row in VOWEL_ROWS.items() for kana in row} | {KANA["ー"][0]: -1}

JAPANESE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
PIECES = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[^A-Za-z]+")

POOL = ThreadPoolExecutor(max_workers=3)


def hiragana(text):
    out = []
    for character in unicodedata.normalize("NFKC", text):
        if 0x30A1 <= ord(character) <= 0x30F6:
            character = chr(ord(character) - 0x60)
        if "ぁ" <= character <= "ゖ" or character == "ー":
            out.append(character)
    return [character for character in out if character in KANA]


# the languages a unit can be in
JA = "ja"
EN = "en"


def tokenize(lines):
    """tokens: (language, id). units: (line, text, language, first token, end token, kana id or 0); one unit per kana
    and one per english syllable. languages are codes: "ja" for kana, "en" for english."""
    tokens, units = [], []
    for line, text in enumerate(lines):
        text = (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\uff07", "'")
        for piece in PIECES.findall(text):
            if piece and piece[0].isascii() and piece[0].isalpha():
                for written, ids in word_syllables(piece):
                    units.append((line, written, EN, len(tokens), len(tokens) + len(ids), 0))
                    tokens.extend((EN, token) for token in ids)
            elif JAPANESE.search(piece):
                for kana in hiragana(piece):
                    units.append((line, kana, JA, len(tokens), len(tokens) + 1, KANA[kana][0]))
                    tokens.append((JA, KANA[kana][0]))
    return tokens, units


def units(text):
    """[(written text, language, sounds)]: one unit per kana and one per english syllable, the pieces that get times;
    language is a code ("ja", "en"), and sounds counts the tokens the unit is aligned with."""
    return [(written, language, end - first) for _, written, language, first, end, _ in tokenize([text])[1]]


def slice_audio(audio):
    total = len(audio)
    frames = max(1, int(round((total * 1000.0 / SAMPLE_RATE) / 20.0)))
    window, step = int(round(WINDOW_S * SAMPLE_RATE)), int(round(STEP_S * SAMPLE_RATE))
    margin = int(round(((WINDOW_S - STEP_S) / 2.0) * 50.0))
    starts = list(range(0, max(1, total - window + 1), step))
    if not starts or starts[-1] + window < total:
        last = max(0, total - window)
        if not starts or last > starts[-1]:
            starts.append(last)
    clips = []
    for start in starts:
        clip = audio[start:min(total, start + window)].astype(np.float32)
        peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
        if peak > 0.95:
            clip = clip * (0.95 / peak)
        clips.append(clip)
    return starts, clips, frames, margin


def stitch(starts, clips, frames, margin, batches, device):
    """average the overlapping windows' outputs, leaving out each window's outer margin."""
    count = len(batches[0])
    sums = [torch.zeros((frames,) + batches[0][j].shape[2:], dtype=torch.float32, device=device) for j in range(count)]
    weight = torch.zeros(frames, dtype=torch.float32, device=device)
    index = 0
    for outputs in batches:
        for row in range(outputs[0].shape[0]):
            start, clip = starts[index], clips[index]
            length = min(outputs[0].shape[1], max(1, int(round((len(clip) * 1000.0 / SAMPLE_RATE) / 20.0))))
            offset = int(round((start * 1000.0 / SAMPLE_RATE) / 20.0))
            left = 0 if index == 0 else min(margin, length // 3)
            right = length if index == len(starts) - 1 else max(left + 1, length - min(margin, length // 3))
            g0, g1 = offset + left, min(frames, offset + right)
            if g1 > g0:
                for j in range(count):
                    sums[j][g0:g1] += outputs[j][row, left:left + g1 - g0].float()
                weight[g0:g1] += 1.0
            index += 1
    covered = weight > 0
    inverse = torch.where(covered, 1.0 / weight.clamp_min(1.0), torch.zeros_like(weight))
    for j in range(count):
        sums[j] = sums[j] * inverse.reshape((-1,) + (1,) * (sums[j].ndim - 1))
    return sums, covered


def normalized(scores, covered):
    if not covered.all():
        scores[~covered] = -math.log(scores.shape[-1])
    return F.log_softmax(scores, dim=-1)


@torch.inference_mode()
def read(model, audio, japanese, english):
    """per 20 ms frame: what the three readers hear and whether there is singing."""
    device = model.device
    starts, clips, frames, margin = slice_audio(audio)
    window, total = int(round(WINDOW_S * SAMPLE_RATE)), len(audio)

    # the side readers take the windows straight from the gpu copy of the song
    wave = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(device)
    pad = max(0, starts[-1] + window - total)
    if pad > 0:
        wave = F.pad(wave, (0, pad))
    first = torch.tensor(starts, device=device, dtype=torch.long)
    x = wave[first[:, None] + torch.arange(window, device=device, dtype=torch.long)[None, :]]
    lengths = torch.tensor([min(window, total - start) for start in starts], device=device, dtype=torch.long)
    mask = torch.arange(window, device=device)[None, :] < lengths[:, None]
    x = x * mask
    peak = x.abs().amax(dim=1, keepdim=True)
    raw = x * torch.where(peak > 0.95, 0.95 / peak.clamp_min(1e-7), torch.ones_like(peak))
    count = lengths.float()[:, None].clamp_min(1.0)
    mean = raw.sum(dim=1, keepdim=True) / count
    variance = ((raw - mean) * mask).pow(2).sum(dim=1, keepdim=True) / count
    scaled = ((raw - mean) / torch.sqrt(variance + 1e-7)) * mask

    letters, syllables, english_letters, english_syllables = [], [], [], []
    for b0 in range(0, len(clips), BATCH):
        b1 = min(len(clips), b0 + BATCH)
        valid = mask[b0:b1].long()
        tokens, voice, phonemes = model.letters(scaled[b0:b1], valid, model.dtype, japanese, english)
        letters.append((tokens, voice) if japanese else (voice,))
        english_letters.append((phonemes,))
        tokens, voice, phonemes = model.syllables(raw[b0:b1], valid, model.dtype, japanese, english)
        syllables.append((tokens, voice) if japanese else (voice,))
        english_syllables.append((phonemes,))
    main = [model.main(clips[b0:b0 + BATCH], device, model.dtype) for b0 in range(0, len(clips), BATCH)]

    def join(batches):
        return stitch(starts, clips, frames, margin, batches, device)

    (kana, english_main, voice_main, vowels), covered = join(main)
    if not covered.all():
        kana[~covered] = -math.log(kana.shape[-1])
        english_main[~covered] = -math.log(english_main.shape[-1])
        vowels[~covered, 0] = 1.0
    kana = F.log_softmax(kana, dim=-1)
    english_main = F.log_softmax(english_main, dim=-1)
    phonemes = english_main
    each = None
    if english:
        (english_letters,), covered = join(english_letters)
        english_letters = normalized(english_letters, covered)
        (english_syllables,), covered = join(english_syllables)
        english_syllables = normalized(english_syllables, covered)
        phonemes = F.log_softmax(0.25 * english_main + 0.50 * english_letters + 0.25 * english_syllables, dim=-1)
        if not japanese:
            each = tuple(t.cpu().numpy() for t in (english_main, english_letters, english_syllables))
    if japanese:
        (letters, voice_letters), covered = join(letters)
        letters = normalized(letters, covered).cpu().numpy()
        (syllables, voice_syllables), covered = join(syllables)
        syllables = normalized(syllables, covered).cpu().numpy()
    else:
        (voice_letters,), _ = join(letters)
        (voice_syllables,), _ = join(syllables)
        letters = syllables = None
    active = torch.stack([voice_main[:, 0], voice_letters[:, 0], voice_syllables[:, 0]], dim=0)
    ending = torch.stack([voice_main[:, 2], voice_letters[:, 2], voice_syllables[:, 2]], dim=0)
    return {
        "kana": kana.cpu().numpy(), "english": phonemes.cpu().numpy(),
        "letters": letters, "syllables": syllables, "english_each": each,
        "active": torch.median(active, dim=0).values.cpu().numpy(),
        "ending": torch.median(ending, dim=0).values.cpu().numpy(),
        "vowels": vowels.cpu().numpy(),
    }


def forced_align(scores, tokens, blank):
    frames, count = scores.shape[0], len(tokens)
    if count == 0 or frames == 0:
        return []
    repeats = sum(1 for i in range(1, count) if tokens[i] == tokens[i - 1])
    if frames < count + repeats:
        edges = np.linspace(0, frames, count + 1)
        return [(int(round(edges[i])), max(int(round(edges[i])) + 1, int(round(edges[i + 1])))) for i in range(count)]
    path, _ = torchaudio.functional.forced_align(
        torch.from_numpy(np.ascontiguousarray(scores, dtype=np.float32)).unsqueeze(0),
        torch.tensor([tokens], dtype=torch.int32), blank=blank,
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


def trace(scores, tokens, blank, active):
    """token spans in frames; frames without singing lean towards blank."""
    n = min(len(active), scores.shape[0])
    quiet = np.where(active[:n] < 0.15)[0]
    if len(quiet) > 0:
        scores = scores.copy()
        penalty = (-5.0 * (1.0 - active[quiet] / 0.15)).astype(np.float32)
        scores[quiet] += penalty[:, None]
        scores[quiet, blank] -= penalty
    return forced_align(scores, tokens, blank)


def trace_main(kana, english, tokens, active):
    if all(language == JA for language, _ in tokens):
        scores, targets = kana, [token for _, token in tokens]
    elif all(language == EN for language, _ in tokens):
        scores, targets = english, [token for _, token in tokens]
    else:
        offset = kana.shape[1] - 1
        scores = np.concatenate([
            np.zeros((kana.shape[0], 1), dtype=np.float32), kana[:, 1:] - kana[:, :1], english[:, 1:] - english[:, :1],
        ], axis=1)
        targets = [(offset + token) if language == EN else token for language, token in tokens]
    return trace(scores, targets, 0, active)


def side_tokens(kana_ids):
    """the letter and syllable readers' tokens for a kana sequence, with each kana's range of them."""
    letters, letter_groups, syllables, syllable_groups = [], [], [], []
    vowel = "a"
    for kana_id in kana_ids:
        kana = KANA_TEXT[kana_id]
        romaji = vowel if kana == "ー" else KANA[kana][1].strip("-")
        first = len(letters)
        for letter in romaji:
            letters.append(LETTERS[letter])
            if letter in "aiueo":
                vowel = letter
        letter_groups.append((first, len(letters)))
        first = len(syllables)
        if SYLLABLES[kana_id - 1]:
            syllables.append(SYLLABLES[kana_id - 1])
        syllable_groups.append((first, len(syllables)))
    return letters, letter_groups, syllables, syllable_groups


def fuse_japanese(main, letters, syllables, line_ids, active):
    """one start per kana from the three readers: their weighted mean when they agree, else the most plausible."""
    count, frames = len(main), len(active)
    starts = np.array([
        [f[0] * 20.0 + START_LAG_MS for f in main],
        [f[0] * 20.0 + 0.0 for f in letters],
        [f[0] * 20.0 + START_LAG_MS for f in syllables],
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
            frame = min(frames - 1, max(0, int(round(s[1] / 20.0))))
            jump = (
                (i + 1 < count and line_ids[i + 1] == line_ids[i] and starts[1, i + 1] - s[1] > 1500.0)
                or (i > 0 and line_ids[i - 1] == line_ids[i] and s[1] - starts[1, i - 1] > 1500.0)
            )
            if abs(s[1] - s[2]) <= 150.0 and active[frame] > 0.40 and not jump:
                out[i] = 0.45 * s[1] + 0.55 * s[2]
                continue
            out[i] = s[0]
            continue
        out[i] = agreed(s, weights)
    return monotonic(out)


def fuse_english(main, letters, syllables):
    count = len(main)
    starts = np.array([
        [f[0] * 20.0 + 0.0 for f in main],
        [f[0] * 20.0 + 0.0 for f in letters],
        [f[0] * 20.0 + 0.0 for f in syllables],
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
    distance = np.abs(s - float(np.median(s)))
    inside = distance <= 110.0
    if not inside.any():
        inside = distance <= 250.0
    if not inside.any():
        inside = np.ones(3, dtype=bool)
    kept = weights * inside
    return float((kept * s).sum() / max(1e-9, kept.sum()))


def monotonic(out):
    for i in range(1, len(out)):
        if out[i] < out[i - 1] + 10.0:
            out[i] = out[i - 1] + 10.0
    return out


def edit_distance(a, b):
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    previous = list(range(m + 1))
    current = [0] * (m + 1)
    for i in range(1, n + 1):
        current[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (0 if ai == b[j - 1] else 1))
        previous, current = current, previous
    return previous[m]


def greedy(scores):
    """(time ms, token) of each token in the best path without its blanks and repeats."""
    out, previous = [], -1
    for t, x in enumerate(np.argmax(scores, axis=-1).tolist() if len(scores) else []):
        if x != 0 and x != previous:
            out.append((t * 20.0, int(x)))
        previous = x
    return out


def heard(scores):
    return [token for _, token in greedy(scores)]


def match_lines(scores, line_tokens, vowels, min_sim=0.28, top_k=4):
    """the lines that were sung, in order: each line's best matches in what was heard, then the best chain of them."""
    stamped = greedy(scores)
    n_heard, n_lines = len(stamped), len(line_tokens)
    if n_heard == 0 or n_lines == 0:
        return list(range(n_lines))
    times = [t for t, _ in stamped]
    ids = [k for _, k in stamped]
    heard_vowels = [vowels.get(k, 0) for k in ids]

    candidates = []
    for tokens in line_tokens:
        m = len(tokens)
        if m == 0:
            candidates.append([])
            continue
        token_vowels = [vowels.get(k, 0) for k in tokens]
        previous, previous_start = [0.0] * (n_heard + 1), list(range(n_heard + 1))
        for i in range(1, m + 1):
            token, vowel = tokens[i - 1], token_vowels[i - 1]
            current = [-1.5 * i] + [0.0] * n_heard
            current_start = [0] * (n_heard + 1)
            for j in range(1, n_heard + 1):
                score = 2.0 if token == ids[j - 1] else (0.9 if (vowel > 0 and vowel == heard_vowels[j - 1]) else -1.5)
                diagonal, up, left = previous[j - 1] + score, previous[j] - 1.5, current[j - 1] - 1.5
                if diagonal >= up and diagonal >= left:
                    current[j], current_start[j] = diagonal, previous_start[j - 1]
                elif up >= left:
                    current[j], current_start[j] = up, previous_start[j]
                else:
                    current[j], current_start[j] = left, current_start[j - 1]
            previous, previous_start = current, current_start
        best, separation = 2.0 * m, max(3, m // 2)
        picked = []
        for end in sorted(range(1, n_heard + 1), key=lambda j: previous[j], reverse=True):
            sim = previous[end] / best
            if sim < (min_sim - 0.04):
                break
            if any(abs(end - other) < separation for other, _, _, _ in picked):
                continue
            start = max(0, min(end - 1, previous_start[end]))
            picked.append((end, times[start], times[end - 1] + 40.0, sim))
            if len(picked) >= top_k:
                break
        candidates.append([(ts, te, sim) for _, ts, te, sim in picked])

    dp, back, best_overall = [], [], (0.0, -1, -1)
    for i in range(n_lines):
        m = max(1, len(line_tokens[i]))
        row, row_back = [], []
        for ci, (ts, _, sim) in enumerate(candidates[i]):
            reward = (sim - min_sim) * (m ** 0.75)
            best_value, best_previous = reward, None
            for j in range(i - 1, -1, -1):
                for cj, (_, te_j, _) in enumerate(candidates[j]):
                    if te_j <= ts + 300.0:
                        bonus = 0.25 if j == i - 1 else (-0.15 if (i - j) > 1 else 0.0)
                        value = dp[j][cj] + reward + bonus
                        if value > best_value:
                            best_value, best_previous = value, (j, cj)
            row.append(best_value)
            row_back.append(best_previous)
            if best_value > best_overall[0]:
                best_overall = (best_value, i, ci)
        dp.append(row)
        back.append(row_back)

    if best_overall[1] < 0:
        return list(range(n_lines))
    kept, i, ci = [], best_overall[1], best_overall[2]
    while i >= 0:
        kept.append(i)
        link = back[i][ci]
        if link is None:
            break
        i, ci = link
    kept.reverse()
    if len(kept) >= 2:
        # empty lines between two kept ones stay
        keep = set(kept)
        for a, b in zip(kept, kept[1:]):
            if b - a <= 3 and all(len(line_tokens[k]) == 0 for k in range(a + 1, b)):
                keep.update(range(a + 1, b))
        kept = sorted(keep)
    return kept


def rescue(features, lines, kept, duration):
    """align only the lines that were sung; the others come back empty."""
    by_line = [[] for _ in lines]
    for original, timed in zip(kept, decode(features, [lines[i] for i in kept], duration, allow_skip=False)):
        by_line[original] = timed
    return by_line


def decode(features, lines, duration, allow_skip=True):
    tokens, units = tokenize(lines)
    if not tokens:
        return [[] for _ in lines]
    kana, english = features["kana"], features["english"]
    letters, syllables = features["letters"], features["syllables"]
    active, ending, vowels = features["active"], features["ending"], features["vowels"]

    # far more lyrics than singing: a short version of the song
    kana_per_line = [[] for _ in lines]
    english_per_line = [[] for _ in lines]
    if allow_skip and len(lines) >= 6:
        for u in units:
            if u[2] == JA and u[5] > 0:
                kana_per_line[u[0]].append(u[5])
            elif u[2] == EN:
                english_per_line[u[0]].extend(tokens[ci][1] for ci in range(u[3], u[4]))
        n_kana = sum(len(x) for x in kana_per_line)
        n_english = sum(len(x) for x in english_per_line)
        sung_s = max(1.0, float(np.sum(active > 0.35)) * 0.02)
        kept = None
        if n_kana >= 40 and (n_kana / sung_s) > 10.5:
            kept = match_lines(kana, kana_per_line, KANA_VOWELS)
        elif n_kana < 40 and n_english >= 80 and (n_english / sung_s) > 26.0:
            kept = match_lines(english, english_per_line, PHONEME_VOWELS, min_sim=0.22)
        if kept is not None and 2 <= len(kept) <= len(lines) - 2:
            return rescue(features, lines, kept, duration)

    frames = kana.shape[0]
    japanese = [ui for ui, u in enumerate(units) if u[2] == JA]
    use_three = letters is not None and len(japanese) > 0
    use_english_three = not use_three and len(japanese) == 0 and features["english_each"] is not None
    starts_by_unit, ends_by_unit = {}, {}

    if use_three:
        kana_ids = [units[ui][5] for ui in japanese]
        line_ids = [units[ui][0] for ui in japanese]
        letter_tokens, letter_groups, syllable_tokens, syllable_groups = side_tokens(kana_ids)
        f1 = POOL.submit(trace_main, kana, english, tokens, active)
        f2 = POOL.submit(trace, letters, letter_tokens, LETTERS_BLANK, active)
        f3 = POOL.submit(trace, syllables, syllable_tokens, 0, active)
        spans, letter_spans, syllable_spans = f1.result(), f2.result(), f3.result()
        by_main = [spans[units[ui][3]] for ui in japanese]
        by_letters = [(letter_spans[a][0], letter_spans[b - 1][1]) if b > a else (0, 1) for a, b in letter_groups]
        by_syllables = [(syllable_spans[a][0], syllable_spans[b - 1][1]) if b > a else (0, 1) for a, b in syllable_groups]
        fused = fuse_japanese(by_main, by_letters, by_syllables, line_ids, active)
        starts_by_unit = {ui: float(fused[k]) for k, ui in enumerate(japanese)}
    elif use_english_three:
        targets = [token for _, token in tokens]
        futures = [POOL.submit(trace, scores, targets, 0, active) for scores in features["english_each"]]
        span_main, span_letters, span_syllables = (future.result() for future in futures)
        spans = span_letters
        by_main = [(span_main[u[3]][0], span_main[u[4] - 1][1]) for u in units]
        by_letters = [(span_letters[u[3]][0], span_letters[u[4] - 1][1]) for u in units]
        by_syllables = [(span_syllables[u[3]][0], span_syllables[u[4] - 1][1]) for u in units]
        fused = fuse_english(by_main, by_letters, by_syllables)
        for ui in range(len(units)):
            starts_by_unit[ui] = float(fused[ui])
            ends_by_unit[ui] = float(np.median([by_main[ui][1], by_letters[ui][1], by_syllables[ui][1]])) * 20.0 + 0.0
    else:
        spans = trace_main(kana, english, tokens, active)

    sounding = 1.0 - vowels[:, 0]
    count = len(units)
    raw_starts, raw_ends = [], []
    for ui, (_, _, language, c0, c1, _) in enumerate(units):
        is_english = language == EN
        if not is_english and ui in starts_by_unit:
            start = max(0.0, min(duration - 1.0, starts_by_unit[ui]))
            end = max(start + 1.0, min(duration, start + 20.0))
        elif is_english and ui in starts_by_unit:
            start = max(0.0, min(duration - 1.0, starts_by_unit[ui]))
            end = max(start + 20.0, min(duration, ends_by_unit[ui]))
        else:
            lag = 0.0 if is_english else START_LAG_MS
            start = max(0.0, min(duration - 1.0, spans[c0][0] * 20.0 + lag))
            end = max(start + 1.0, min(duration, spans[c1 - 1][1] * 20.0 + lag))
        raw_starts.append(start)
        raw_ends.append(end)
    for i in range(1, count):
        if raw_starts[i] < raw_starts[i - 1] + 10.0:
            raw_starts[i] = min(duration - 1.0, raw_starts[i - 1] + 10.0)
            raw_ends[i] = max(raw_ends[i], raw_starts[i] + 1.0)

    # each unit ends where its singing stops, or where the next one starts
    unit_spans, previous_vowel = [], 1
    for i, (line, _, language, _, _, kana_id) in enumerate(units):
        is_english = language == EN
        vowel = 0 if is_english else KANA_VOWELS.get(kana_id, 0)
        if vowel == -1:
            vowel = previous_vowel
        elif vowel > 0:
            previous_vowel = vowel
        start, end = raw_starts[i], raw_ends[i]
        following = raw_starts[i + 1] if i + 1 < count else duration
        same_line = (i + 1 < count) and (units[i + 1][0] == line)
        end_lag = 10.0 if is_english else END_LAG_MS
        if same_line and (following - end) <= 220.0:
            close = max(start + 10.0, following)
        else:
            threshold = 0.55 if same_line else 0.65
            first, limit = max(0, int(round(end / 20.0))), min(frames, int(round(following / 20.0)))
            stop = min(limit, first + 400)
            level = float(np.max(active[max(0, first - 1):max(first + 1, min(stop, first + 5))])) if first < frames else 0.5
            if level < threshold:
                threshold = min(threshold, max(0.15, 0.65 * level))
            last, dip, stopped = first, 0, False
            for f in range(first, stop):
                if not is_english and vowel > 0:
                    match = vowels[f, vowel] / max(1e-4, float(sounding[f]))
                    signal = 0.75 * float(active[f]) + 0.25 * float(sounding[f]) * (0.4 + 0.6 * match)
                else:
                    signal = float(active[f])
                if signal >= threshold:
                    last = f + 1
                    dip = 0
                else:
                    dip += 1
                    if dip >= 3:
                        stopped = True
                        break
            if not stopped and stop == limit and same_line:
                close = max(start + 10.0, following)
            else:
                if last > first:
                    low, high = max(first, last - 3), min(stop, last + 4)
                    if high > low:
                        peak = low + int(np.argmax(ending[low:high]))
                        if float(ending[peak]) >= 0.35:
                            last = peak + 1
                close = max(end, min(following, last * 20.0 + end_lag))
        unit_spans.append((start, min(duration, max(start + 20.0, close))))

    # many lines that do not match what was heard: retry as a short version
    if allow_skip and len(lines) >= 6:
        units_by_line = defaultdict(list)
        for ui, u in enumerate(units):
            units_by_line[u[0]].append(ui)
        use_english = sum(len(x) for x in kana_per_line) < 40
        checked = bad = 0
        for line in range(len(lines)):
            uidxs = units_by_line.get(line, [])
            line_tokens = english_per_line[line] if use_english else kana_per_line[line]
            if len(line_tokens) < (6 if use_english else 3):
                continue
            checked += 1
            ls, le = unit_spans[uidxs[0]][0], unit_spans[uidxs[-1]][1]
            seconds = max(0.05, (le - ls) / 1000.0)
            rate = (len(line_tokens) / seconds) if use_english else (len(uidxs) / seconds)
            fs = min(frames - 1, max(0, int(round(ls / 20.0))))
            fe = min(frames, max(fs + 1, int(round(le / 20.0))))
            if rate > (32.0 if use_english else 15.0) or float(np.mean(active[fs:fe])) < 0.22:
                bad += 1
                continue
            scores = english if use_english else kana
            if edit_distance(line_tokens, heard(scores[fs:fe])) / len(line_tokens) > 0.78:
                bad += 1
        if checked >= 6 and bad >= max(3, int(round(0.18 * checked))):
            kept = (
                match_lines(english, english_per_line, PHONEME_VOWELS, min_sim=0.22)
                if use_english
                else match_lines(kana, kana_per_line, KANA_VOWELS)
            )
            if 2 <= len(kept) <= len(lines) - 2:
                return rescue(features, lines, kept, duration)

    by_line = [[] for _ in lines]
    for (line, text, _, _, _, _), (start, end) in zip(units, unit_spans):
        by_line[line].append({"text": text, "start_ms": round(float(start), 1), "end_ms": round(float(end), 1)})
    return by_line


def align(model, audio, lines):
    """time each line's units against float32 16 khz mono `audio`. returns per line a list of
    {text, start_ms, end_ms}; a line that is not sung (or has nothing to sing) is []."""
    _, units = tokenize(lines)
    if not units:
        return [[] for _ in lines]
    japanese = any(u[2] == JA for u in units)
    english = any(u[2] == EN for u in units)
    features = read(model, audio, japanese, english)
    return decode(features, lines, len(audio) * 1000.0 / SAMPLE_RATE)
