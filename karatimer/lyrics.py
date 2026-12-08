import re
import unicodedata
from functools import cache

import fugashi
import unidic

READING = re.compile(r"\{([^{}]*)\}")
LATIN = re.compile("([A-Za-z]+(?:['’][A-Za-z]+)*)")
KANA = re.compile(r"[ぁ-ゔァ-ヴー]+")
KANA_RUNS = re.compile(r"[ぁ-ゔァ-ヴー]+|[^ぁ-ゔァ-ヴー]+")
SMALL = set("ぁぃぅぇぉゃゅょゎ")
GLIDE_HEADS = set("いうきぎくぐしじすずちつてでとどにひびぴふみりゔ")
VOWELS = {character: vowel for vowel, row in (
    ("a", "あかさたなはまやらわがざだばぱぁゃゎ"), ("i", "いきしちにひみりぎじぢびぴぃ"),
    ("u", "うくすつぬふむゆるぐずづぶぷぅゅゔ"), ("e", "えけせてねへめれげぜでべぺぇ"),
    ("o", "おこそとのほもよろをごぞどぼぽぉょ"),
) for character in row}


def hiragana(text):
    output = []
    for character in unicodedata.normalize("NFKC", text):
        if "ァ" <= character <= "ヶ":
            character = chr(ord(character) - 0x60)
        if character == "ゔ":
            character = "ぶ"
        if "ぁ" <= character <= "ゖ" or character == "ー":
            output.append(character)
    return "".join(output)


def joins(previous, small):
    if small in "ゃゅょゎ":
        return True
    return previous[-1] in GLIDE_HEADS and VOWELS.get(previous[-1]) != VOWELS[small]


def moras(text):
    output = []
    for character in text:
        small = hiragana(character)
        if small in SMALL and output and joins(hiragana(output[-1]), small):
            output[-1] += character
        else:
            output.append(character)
    return output


def kana_groups(text):
    return [(mora, [hiragana(mora)]) for mora in moras(text)]


@cache
def tagger():
    return fugashi.Tagger(f'-d "{unidic.DICDIR}"')


def feature(word, name):
    value = getattr(word.feature, name, None)
    return hiragana(value) if value and value != "*" else ""


def split_word(surface, reading):
    runs = KANA_RUNS.findall(surface)
    pattern = "".join(f"({re.escape(hiragana(run))})" if KANA.fullmatch(run) else "(.+?)" for run in runs)
    match = re.fullmatch(pattern, reading)
    return zip(runs, match.groups(), strict=True) if match else [(surface, reading)]


def japanese(text):
    groups, position = [], 0
    for word in tagger()(text):
        surface = word.surface
        index = text.find(surface, position)
        if index < 0:
            continue
        groups.append((text[position:index], []))
        position = index + len(surface)
        reading = feature(word, "kana") or feature(word, "pron")
        if surface in ("は", "へ", "を") and word.feature.pos1 == "助詞":
            groups.append((surface, [feature(word, "pron") or surface]))
        elif KANA.fullmatch(surface):
            groups.extend(kana_groups(surface))
        elif KANA.search(surface):
            for piece, part in split_word(surface, reading or hiragana(surface)):
                groups.extend(kana_groups(piece) if KANA.fullmatch(piece) else [(piece, moras(part))])
        else:
            sung = any(character.isalnum() for character in surface)
            groups.append((surface, moras(reading) if sung else []))
    groups.append((text[position:], []))
    return groups


def segment(line):
    groups = []
    for index, piece in enumerate(READING.split(line)):
        if index % 2 and "|" in piece:
            base, *parts = re.split(r"[|,]", piece)
            groups.append((base, [part for part in parts if part]))
            continue
        for inner, text in enumerate(LATIN.split(piece)):
            if inner % 2:
                groups.append((text, [text.replace("’", "'")]))
            elif re.search(r"\w", text):
                groups.extend(japanese(text))
            else:
                groups.append((text, []))
    return [group for group in groups if group[0]]
