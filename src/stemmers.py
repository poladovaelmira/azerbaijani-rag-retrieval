MIN_STEM = 3  # default minimum stem length

# Multi-letter inflectional suffixes (plural, possessive, case, copula).
# First version: must be reviewed by a native speaker; document every change.
MULTI = [
    "lar", "lər", "ları", "ləri",
    "ım", "im", "um", "üm", "ın", "in", "un", "ün",
    "mız", "miz", "muz", "müz", "nız", "niz", "nuz", "nüz",
    "sı", "si", "su", "sü", "nı", "ni", "nu", "nü",
    "nın", "nin", "nun", "nün",
    "da", "də", "dan", "dən", "ya", "yə", "la", "lə",
    "dır", "dir", "dur", "dür",
]
SINGLE = ["a", "ə", "ı", "i", "u", "ü"]  # single-letter vowel endings


def make_suffix_stripper(max_passes=3, min_stem=MIN_STEM, single_letters=True):
    """Build a rule-based suffix stripper (longest match first).
    max_passes: how many suffixes may be removed from one word.
    min_stem: a stem is never cut shorter than this many characters.
    single_letters: whether single-letter vowel endings may be removed."""
    suffixes = MULTI + (SINGLE if single_letters else [])
    suffixes = sorted(suffixes, key=len, reverse=True)

    def strip(token):
        for _ in range(max_passes):
            for suf in suffixes:
                if token.endswith(suf) and len(token) - len(suf) >= min_stem:
                    token = token[: -len(suf)]
                    break
            else:
                break  # no suffix matched in this pass
        return token

    return strip


# default = the original L2 configuration (3 passes, min stem 3, single letters on)
suffix_strip = make_suffix_stripper()


def prefix_stem(token, n):
    """L1: keep only the first n characters of the word."""
    return token[:n]


def char_ngrams(token, n):
    """L3: character n-grams of the word, with boundary markers."""
    padded = f"#{token}#"
    if len(padded) <= n:
        return [padded]
    return [padded[i:i + n] for i in range(len(padded) - n + 1)]