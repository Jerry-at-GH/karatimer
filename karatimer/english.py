import gzip
import re
from functools import cache
from pathlib import Path

PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y",
    "Z", "ZH",
]
PHONEME_TOKENS = {phoneme: token for token, phoneme in enumerate(PHONEMES, 1)}
VOWEL_PHONEMES = frozenset(PHONEMES[:15])

VOWEL_LETTERS = frozenset("aeiouy")
LETTER_ONSETS = frozenset({
    "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr", "ph", "pl", "pr",
    "qu", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st", "sw", "th", "tr", "tw", "wh", "wr",
    "scr", "shr", "spl", "spr", "str", "thr",
})
PHONEME_ONSETS_2 = frozenset({
    "P R", "T R", "K R", "B R", "D R", "G R", "F R", "TH R", "SH R",
    "P L", "K L", "B L", "G L", "F L", "S L", "T W", "K W", "D W", "G W", "S W", "TH W",
    "S P", "S T", "S K", "S M", "S N", "S F",
    "P Y", "B Y", "K Y", "G Y", "F Y", "V Y", "HH Y", "M Y", "N Y", "T Y", "D Y", "S Y",
})
PHONEME_ONSETS_3 = frozenset({"S P R", "S T R", "S K R", "S P L", "S K W", "S P Y", "S T Y", "S K Y"})
SPELLING = (
    ("tion", ("SH", "AH", "N")), ("sion", ("ZH", "AH", "N")), ("ough", ("OW",)), ("igh", ("AY",)),
    ("eigh", ("EY",)), ("tch", ("CH",)), ("dge", ("JH",)), ("sch", ("S", "K")), ("chr", ("K", "R")),
    ("qu", ("K", "W")), ("ch", ("CH",)), ("sh", ("SH",)), ("th", ("TH",)), ("ph", ("F",)),
    ("wh", ("W",)), ("gh", ()), ("kn", ("N",)), ("wr", ("R",)), ("ck", ("K",)), ("ng", ("NG",)), ("nk", ("NG", "K")),
    ("ee", ("IY",)), ("ea", ("IY",)), ("oo", ("UW",)), ("ou", ("AW",)), ("ow", ("OW",)),
    ("ai", ("EY",)), ("ay", ("EY",)), ("oi", ("OY",)), ("oy", ("OY",)), ("au", ("AO",)), ("aw", ("AO",)),
    ("ie", ("IY",)), ("ei", ("EY",)), ("ue", ("UW",)), ("ui", ("UW",)), ("er", ("ER",)), ("ir", ("ER",)), ("ur", ("ER",)),
    ("ar", ("AA", "R")), ("or", ("AO", "R")),
)
LETTER_PHONEMES = {
    "a": ("AE",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH",), "f": ("F",), "g": ("G",),
    "h": ("HH",), "i": ("IH",), "j": ("JH",), "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",),
    "o": ("AA",), "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",), "u": ("AH",),
    "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("IY",), "z": ("Z",),
}


@cache
def dictionary():
    words = {}
    with gzip.open(Path(__file__).with_name("english.tsv.gz"), "rt", encoding="utf-8") as file:
        for line in file:
            word, phonemes = line.rstrip("\n").split("\t", 1)
            words[word] = phonemes.split(" ")
    return words


def pronounce(word):
    words = dictionary()
    word = re.sub(r"[^a-z']", "", word.lower())
    if not word:
        return []
    if word in words:
        return words[word]
    if word.endswith("'s") and word[:-2] in words:
        base = words[word[:-2]]
        return base + (["IH", "Z"] if base[-1] in ("S", "Z", "SH", "ZH", "CH", "JH") else ["Z"])
    if word.endswith("s") and len(word) > 3 and word[:-1] in words:
        return words[word[:-1]] + ["Z"]
    if word.endswith("ed") and len(word) > 4 and word[:-2] in words:
        return words[word[:-2]] + ["D"]
    if word.endswith("ing") and len(word) > 5 and word[:-3] in words:
        return words[word[:-3]] + ["IH", "NG"]
    spelled = word.replace("'", "")
    if (len(spelled) > 2 and spelled.endswith("e") and any(c in VOWEL_LETTERS for c in spelled[:-1])
            and not (len(spelled) >= 3 and spelled[-2] == "l" and spelled[-3] not in VOWEL_LETTERS)):
        spelled = spelled[:-1]
    out, i = [], 0
    while i < len(spelled):
        for pattern, phonemes in SPELLING:
            if spelled.startswith(pattern, i):
                out.extend(phonemes)
                i += len(pattern)
                break
        else:
            letter = spelled[i]
            if i == 0 and letter == "y":
                out.append("Y")
            elif letter in LETTER_PHONEMES and not (i > 0 and spelled[i] == spelled[i - 1] and letter not in "aeiou"):
                out.extend(LETTER_PHONEMES[letter])
            i += 1
    return out


def split_syllables(phonemes):
    vowels = [i for i, p in enumerate(phonemes) if p in VOWEL_PHONEMES]
    if len(vowels) <= 1:
        return [phonemes] if phonemes else []
    cuts = [0]
    for k in range(len(vowels) - 1):
        c0, c1 = vowels[k] + 1, vowels[k + 1]
        if c1 - c0 <= 1:
            cut = c0
        elif c1 - c0 == 2:
            cut = c0 if f"{phonemes[c0]} {phonemes[c0 + 1]}" in PHONEME_ONSETS_2 else c0 + 1
        else:
            three = f"{phonemes[c1 - 3]} {phonemes[c1 - 2]} {phonemes[c1 - 1]}"
            two = f"{phonemes[c1 - 2]} {phonemes[c1 - 1]}"
            cut = (c1 - 3) if three in PHONEME_ONSETS_3 else ((c1 - 2) if two in PHONEME_ONSETS_2 else c1 - 1)
        cuts.append(cut)
    cuts.append(len(phonemes))
    return [phonemes[cuts[k]:cuts[k + 1]] for k in range(len(cuts) - 1)]


def split_word(word, count):
    if count <= 1 or len(word) <= 1:
        return [word]
    lower = word.lower()
    if lower.endswith("n't") and len(lower) >= 5 and count >= 2 and lower[-4] not in VOWEL_LETTERS:
        return split_word(word[:-3], count - 1) + [word[-3:]]
    spans, i = [], 0
    while i < len(lower):
        if lower[i] in VOWEL_LETTERS:
            j = i + 1
            while j < len(lower) and lower[j] in VOWEL_LETTERS:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    if (len(spans) > count and spans[-1] == (len(lower) - 1, len(lower)) and lower[-1] == "e"
            and not (len(lower) >= 3 and lower[-2] == "l" and lower[-3] not in VOWEL_LETTERS)):
        spans.pop()
    while len(spans) > count:
        best = min(range(1, len(spans)), key=lambda k: spans[k][0] - spans[k - 1][1])
        spans[best - 1] = (spans[best - 1][0], spans[best][1])
        spans.pop(best)
    while len(spans) < count:
        best = max(range(len(spans)), key=lambda k: spans[k][1] - spans[k][0]) if spans else -1
        if best >= 0 and (spans[best][1] - spans[best][0]) >= 2:
            a, b = spans[best]
            middle = a + (b - a) // 2
            spans[best:best + 1] = [(a, middle), (middle, b)]
        else:
            cuts = [round(len(word) * j / count) for j in range(count + 1)]
            return [word[cuts[j]:cuts[j + 1]] for j in range(count) if cuts[j + 1] > cuts[j]]
    cuts = [0]
    for k in range(count - 1):
        c0, c1 = spans[k][1], spans[k + 1][0]
        consonants = lower[c0:c1]
        if len(consonants) <= 1:
            cut = c0
        elif len(consonants) == 2:
            cut = c0 if consonants in LETTER_ONSETS else c0 + 1
        else:
            cut = c1 - 3 if consonants[-3:] in LETTER_ONSETS else (c1 - 2 if consonants[-2:] in LETTER_ONSETS else c0 + 1)
        cuts.append(cut)
    cuts.append(len(word))
    parts = [word[cuts[k]:cuts[k + 1]] for k in range(count)]
    return parts if all(parts) else [word]


def word_syllables(word):
    phonemes = pronounce(word)
    if not phonemes:
        return []
    syllables = split_syllables(phonemes)
    pieces = split_word(word, len(syllables))
    if len(pieces) != len(syllables):
        pieces, syllables = [word], [phonemes]
    out = []
    for piece, syllable_phonemes in zip(pieces, syllables):
        phoneme_tokens = [PHONEME_TOKENS[phoneme] for phoneme in syllable_phonemes if phoneme in PHONEME_TOKENS]
        if phoneme_tokens:
            out.append((piece, phoneme_tokens))
    return out
