import numpy as np
import soundfile
import torch
import torchaudio
from torch.nn import functional as F

from karatimer.lyrics import hiragana, segment
from karatimer.model import SAMPLE_RATE, load

FRAME_MS = 20.0
FRAME = SAMPLE_RATE // 50
WINDOW = 14 * SAMPLE_RATE
STEP = 10 * SAMPLE_RATE
BATCH = 32

KANA = {kana: (index, romaji) for index, (kana, romaji) in enumerate(zip(
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎー",
    "a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho ma mi mu me mo "
    "ya yu yo ra ri ru re ro wa o n ga gi gu ge go za ji zu ze zo da ji zu de do ba bi bu be bo pa pi pu pe po "
    "a i u e o t ya yu yo - -".split(), strict=True), 1)}
LETTERS = {letter: index for index, letter in enumerate("abcdefghijklmnopqrstuvwxyz'", 1)}
LETTERS_BLANK = 29
SYLLABLES = [
    5, 57, 136, 31, 93, 65, 67, 69, 66, 68, 115, 120, 125, 116, 124, 127, 20, 132, 128, 130, 84, 86, 88, 85,
    87, 49, 51, 37, 50, 52, 75, 77, 79, 76, 78, 150, 154, 153, 105, 107, 109, 106, 108, 144, 93, 4, 40, 42,
    44, 41, 43, 156, 61, 160, 157, 159, 25, 61, 160, 26, 28, 7, 9, 11, 8, 10, 95, 97, 99, 96, 98, 5, 57, 136,
    31, 93, 23, 150, 154, 153, 0, 0,
]


def stitch(chunks, starts, length, total):
    output = chunks.new_zeros(total, chunks.shape[2])
    count = chunks.new_zeros(total, 1)
    size = min(chunks.shape[1], max(1, round(length / FRAME)))
    trim = min((WINDOW - STEP) // 2 // FRAME, size // 3)
    for index, (start, chunk) in enumerate(zip(starts, chunks, strict=True)):
        offset = round(start / FRAME)
        left = trim if index else 0
        right = min(total - offset, size - trim if index < len(starts) - 1 else size)
        output[offset + left:offset + right] += chunk[left:right]
        count[offset + left:offset + right] += 1
    return output / count.clamp_min(1)


@torch.inference_mode()
def read(model, audio, japanese):
    total = max(1, round(len(audio) / FRAME))
    last = max(0, len(audio) - WINDOW)
    starts = [*range(0, last, STEP), last]
    length = min(len(audio), WINDOW)
    clips = torch.stack([torch.from_numpy(audio[start:start + length]) for start in starts]).cuda()
    clips = clips * (0.95 / clips.abs().amax(1, keepdim=True).clamp_min(0.95))
    batches = clips.split(BATCH)

    def join(outputs):
        return [stitch(torch.cat(parts), starts, length, total) for parts in zip(*outputs, strict=True)]

    kana, latin, vowel, voice = join([model.main(batch) for batch in batches])
    voices = [voice]
    sides = []
    if japanese:
        mask = F.pad(torch.ones_like(clips, dtype=torch.long), (0, WINDOW - length))
        centered = clips - clips.sum(1, keepdim=True) / length
        scaled = centered / torch.sqrt(centered.pow(2).sum(1, keepdim=True) / length + 1e-7)
        for reader, inputs in ((model.letters, scaled), (model.syllables, clips)):
            inputs = F.pad(inputs, (0, WINDOW - length))
            tokens, voice = join([
                reader(*batch) for batch in zip(inputs.split(BATCH), mask.split(BATCH), strict=True)
            ])
            sides.append(tokens.log_softmax(-1).cpu().numpy())
            voices.append(voice)
    voice = torch.stack(voices).median(0).values
    return (
        kana.log_softmax(-1).cpu().numpy(), latin.log_softmax(-1).cpu().numpy(),
        vowel.cpu().numpy(), voice[:, 0].cpu().numpy(), voice[:, 2].cpu().numpy(), sides,
    )


def trace(scores, tokens, blank, active):
    frames = len(scores)
    if frames < len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:], strict=False)):
        edges = np.linspace(0, frames, len(tokens) + 1).round().astype(int)
        return [(int(a), max(int(a) + 1, int(b))) for a, b in zip(edges, edges[1:], strict=False)]
    scores = scores.copy()
    quiet = np.flatnonzero(active < 0.15)
    penalty = (5.0 * (1.0 - active[quiet] / 0.15)).astype(np.float32)
    scores[quiet] -= penalty[:, None]
    scores[quiet, blank] += penalty
    path, _ = torchaudio.functional.forced_align(
        torch.from_numpy(scores)[None], torch.tensor([tokens], dtype=torch.int32), blank=blank,
    )
    path = path[0].tolist()
    spans, frame = [], 0
    for token in tokens:
        while path[frame] != token:
            frame += 1
        start = frame
        while frame < frames and path[frame] == token:
            frame += 1
        spans.append((start, frame))
    return spans


def trace_main(kana, latin, tokens, active):
    offset = kana.shape[1] - 1
    if all(is_latin for is_latin, _ in tokens):
        scores, offset = latin, 0
    elif not any(is_latin for is_latin, _ in tokens):
        scores = kana
    else:
        scores = np.concatenate((
            np.zeros((len(kana), 1), dtype=np.float32), kana[:, 1:] - kana[:, :1], latin[:, 1:] - latin[:, :1],
        ), 1)
    return trace(scores, [token + offset if is_latin else token for is_latin, token in tokens], 0, active)


def trace_side(scores, groups, blank, active):
    tokens = [token for group in groups for token in group]
    if not tokens:
        return [0] * len(groups)
    spans = iter(trace(scores, tokens, blank, active))
    return [[next(spans)[0] for _ in group][0] if group else 0 for group in groups]


def letter_groups(kana):
    groups, vowel = [], "a"
    for character in kana:
        romaji = KANA[character][1]
        romaji = vowel if character == "ー" else romaji.strip("-")
        groups.append([LETTERS[letter] for letter in romaji])
        if romaji and romaji[-1] in "aiueo":
            vowel = romaji[-1]
    return groups


def vowel_classes(kana):
    classes, previous = [], 1
    for character in kana:
        if character == "ー":
            classes.append(previous)
            continue
        vowel = {"ん": 6, "っ": 7, "ゎ": 0}.get(character)
        if vowel is None:
            vowel = "aiueo".index(KANA[character][1][-1]) + 1
        previous = vowel or previous
        classes.append(vowel)
    return classes


def fuse(main, letters, syllables, lines, active):
    starts = np.array([main, letters, syllables], dtype=np.float64) * FRAME_MS + np.array([[-10.0], [0.0], [-10.0]])
    weights = np.array([0.35, 0.30, 0.35])
    output = []
    for index, (a, b, c) in enumerate(starts.T):
        if max(abs(a - b), abs(a - c)) > 350.0:
            if abs(a - b) <= 200.0:
                start = 0.55 * a + 0.45 * b
            elif abs(a - c) <= 200.0:
                start = 0.50 * a + 0.50 * c
            else:
                frame = min(len(active) - 1, max(0, round(b / FRAME_MS)))
                jump = any(
                    0 <= other < len(lines) and lines[other] == lines[index]
                    and (starts[1, other] - b) * (other - index) > 1500.0
                    for other in (index - 1, index + 1)
                )
                agree = abs(b - c) <= 150.0 and active[frame] > 0.40 and not jump
                start = 0.45 * b + 0.55 * c if agree else a
        else:
            distance = np.abs(starts[:, index] - np.median(starts[:, index]))
            kept = weights * (distance <= 110.0)
            start = (kept * starts[:, index]).sum() / kept.sum()
        output.append(max(start, output[-1] + 10.0) if output else start)
    return output


def release(start, end, following, same_line, vowel, vowels, active, ending):
    if same_line and following - end <= 220.0:
        return max(start + 10.0, following)
    total = len(active)
    first = max(0, round(end / FRAME_MS))
    limit = min(total, round(following / FRAME_MS))
    stop = min(limit, first + 400)
    threshold = 0.55 if same_line else 0.65
    level = float(active[max(0, first - 1):max(first + 1, min(stop, first + 5))].max()) if first < total else 0.5
    if level < threshold:
        threshold = min(threshold, max(0.15, 0.65 * level))
    last, dip = first, 0
    for frame in range(first, stop):
        signal = float(active[frame])
        if vowel:
            sounding = float(1.0 - vowels[frame, 0])
            match = vowels[frame, vowel] / max(1e-4, sounding)
            signal = 0.75 * signal + 0.25 * sounding * (0.4 + 0.6 * match)
        if signal >= threshold:
            last, dip = frame + 1, 0
        else:
            dip += 1
            if dip == 3:
                break
    if dip < 3 and stop == limit and same_line:
        return max(start + 10.0, following)
    if last > first:
        low, high = max(first, last - 3), min(stop, last + 4)
        peak = low + int(ending[low:high].argmax())
        if ending[peak] >= 0.35:
            last = peak + 1
    return max(end, min(following, last * FRAME_MS + (20.0 if vowel is not None else 10.0)))


def time_units(model, audio, tokens, units):
    duration = len(audio) * 1000.0 / SAMPLE_RATE
    japanese = [index for index, (_, kana, _, _) in enumerate(units) if kana]
    kana, latin, vowels, active, ending, sides = read(model, audio, bool(japanese))
    spans = trace_main(kana, latin, tokens, active)
    fused, classes = {}, {}
    if japanese:
        text = [units[index][1] for index in japanese]
        letters = trace_side(sides[0], letter_groups(text), LETTERS_BLANK, active)
        syllables = trace_side(sides[1], [
            [SYLLABLES[KANA[character][0] - 1]] if SYLLABLES[KANA[character][0] - 1] else [] for character in text
        ], 0, active)
        main = [spans[units[index][2]][0] for index in japanese]
        lines = [units[index][0] for index in japanese]
        fused = dict(zip(japanese, fuse(main, letters, syllables, lines, active), strict=True))
        classes = dict(zip(japanese, vowel_classes(text), strict=True))

    starts, ends = [], []
    for index, (_, _, first, last) in enumerate(units):
        if index in fused:
            start = max(0.0, min(duration - 1.0, fused[index]))
            end = start + 20.0
        else:
            start = max(0.0, min(duration - 1.0, spans[first][0] * FRAME_MS - 16.0))
            end = spans[last - 1][1] * FRAME_MS - 16.0
        end = max(start + 1.0, min(duration, end))
        if starts and start < starts[-1] + 10.0:
            start = min(duration - 1.0, starts[-1] + 10.0)
            end = max(end, start + 1.0)
        starts.append(start)
        ends.append(end)

    output = []
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        more = index + 1 < len(units)
        following = starts[index + 1] if more else duration
        same_line = more and units[index + 1][0] == units[index][0]
        end = release(start, end, following, same_line, classes.get(index), vowels, active, ending)
        output.append((round(float(start), 1), round(float(min(duration, max(start + 20.0, end))), 1)))
    return output


def align(lines, audio):
    wave, rate = soundfile.read(audio, dtype="float32")
    if wave.ndim != 1 or rate != SAMPLE_RATE or not len(wave):
        raise ValueError("audio must be nonempty mono 16 kHz")
    tokens, units, output, slots = [], [], [], []
    for line, text in enumerate(lines):
        output.append([])
        for base, parts in segment(text):
            timed = []
            output[-1].append((base, timed))
            for part in parts:
                first = len(units)
                kana = hiragana(part)
                for character in kana:
                    if character in KANA:
                        units.append((line, character, len(tokens), len(tokens) + 1))
                        tokens.append((False, KANA[character][0]))
                letters = [] if kana else [(True, LETTERS[letter]) for letter in part.lower() if letter in LETTERS]
                if letters:
                    units.append((line, None, len(tokens), len(tokens) + len(letters)))
                    tokens.extend(letters)
                if len(units) > first:
                    slots.append((timed, part, first, len(units) - 1))
    if not units:
        raise ValueError("lyrics have nothing to sing")
    times = time_units(load(), wave, tokens, units)
    for timed, part, first, last in slots:
        timed.append((part, times[first][0], times[last][1]))
    return output
