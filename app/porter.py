"""The original Porter (1980) stemming algorithm, implemented in pure Python.

The implementation follows the published algorithm directly.  It deliberately
does not depend on NLTK or any other NLP package.
"""

from __future__ import annotations

from functools import lru_cache

_VOWELS = frozenset("aeiou")


class PorterStemmer:
    """Stem one word at a time with Martin Porter's 1980 suffix rules."""

    def __init__(self) -> None:
        self.word = ""

    # -- character predicates -------------------------------------------------
    def _cons(self, i: int) -> bool:
        ch = self.word[i]
        if ch in _VOWELS:
            return False
        if ch == "y":
            return True if i == 0 else not self._cons(i - 1)
        return True

    def _measure(self, word: str | None = None) -> int:
        """Number of VC sequences in *word* (or the current stem)."""
        text = self.word if word is None else word
        if not text:
            return 0
        n = 0
        i = 0
        length = len(text)

        def cons(pos: int) -> bool:
            if text[pos] in _VOWELS:
                return False
            if text[pos] == "y":
                return True if pos == 0 else not cons(pos - 1)
            return True

        while True:
            if i >= length:
                return n
            if not cons(i):
                break
            i += 1
        i += 1
        while True:
            while True:
                if i >= length:
                    return n
                if cons(i):
                    break
                i += 1
            i += 1
            n += 1
            while True:
                if i >= length:
                    return n
                if not cons(i):
                    break
                i += 1
            i += 1

    def _vowel_in_stem(self) -> bool:
        return any(not self._cons(i) for i in range(len(self.word)))

    def _double_consonant(self, i: int) -> bool:
        return i >= 1 and self.word[i] == self.word[i - 1] and self._cons(i)

    def _cvc(self, i: int) -> bool:
        if i < 2:
            return False
        if not self._cons(i) or self._cons(i - 1) or not self._cons(i - 2):
            return False
        return self.word[i] not in "wxy"

    # -- rule helpers ---------------------------------------------------------
    def _replace(self, suffix: str, replacement: str, minimum: int = 1) -> bool:
        if not self.word.endswith(suffix):
            return False
        stem = self.word[: len(self.word) - len(suffix)]
        if self._measure(stem) > minimum - 1:
            self.word = stem + replacement
            return True
        return False

    def _apply(self, rules: tuple[tuple[str, str], ...], minimum: int) -> None:
        for suffix, replacement in rules:
            if self.word.endswith(suffix):
                stem = self.word[: len(self.word) - len(suffix)]
                if self._measure(stem) > minimum:
                    self.word = stem + replacement
                return

    # -- algorithm ------------------------------------------------------------
    def stem(self, word: str) -> str:
        if not isinstance(word, str):
            raise TypeError("PorterStemmer.stem expects a string")
        if len(word) <= 2:
            return word
        self.word = word.lower()

        self._step1ab()
        self._step1c()
        self._step2()
        self._step3()
        self._step4()
        self._step5()
        return self.word

    def _step1ab(self) -> None:
        b = self.word
        if b.endswith("sses"):
            self.word = b[:-2]
        elif b.endswith("ies"):
            self.word = b[:-2]
        elif b.endswith("ss"):
            pass
        elif b.endswith("s"):
            self.word = b[:-1]
        b = self.word

        if b.endswith("eed"):
            stem = b[:-3]
            if self._measure(stem) > 0:
                self.word = stem + "ee"
            return

        for suffix in ("ed", "ing"):
            if b.endswith(suffix):
                stem = b[: -len(suffix)]
                if not any(not self._cons_local(stem, i) for i in range(len(stem))):
                    return
                self.word = stem
                if self.word.endswith("at"):
                    self.word += "e"
                elif self.word.endswith("bl"):
                    self.word += "e"
                elif self.word.endswith("iz"):
                    self.word += "e"
                elif self._double_consonant(len(self.word) - 1):
                    if self.word[-1] not in "lsz":
                        self.word = self.word[:-1]
                elif self._measure() == 1 and self._cvc(len(self.word) - 1):
                    self.word += "e"
                return

    @staticmethod
    def _cons_local(text: str, i: int) -> bool:
        ch = text[i]
        if ch in _VOWELS:
            return False
        if ch == "y":
            return True if i == 0 else not PorterStemmer._cons_local(text, i - 1)
        return True

    def _step1c(self) -> None:
        if self.word.endswith("y") and self._vowel_in_stem():
            self.word = self.word[:-1] + "i"

    def _step2(self) -> None:
        self._apply(
            (
                ("ational", "ate"),
                ("tional", "tion"),
                ("enci", "ence"),
                ("anci", "ance"),
                ("izer", "ize"),
                ("bli", "ble"),
                ("alli", "al"),
                ("entli", "ent"),
                ("eli", "e"),
                ("ousli", "ous"),
                ("ization", "ize"),
                ("ation", "ate"),
                ("ator", "ate"),
                ("alism", "al"),
                ("iveness", "ive"),
                ("fulness", "ful"),
                ("ousness", "ous"),
                ("aliti", "al"),
                ("iviti", "ive"),
                ("biliti", "ble"),
                ("logi", "log"),
            ),
            0,
        )

    def _step3(self) -> None:
        self._apply(
            (
                ("icate", "ic"),
                ("ative", ""),
                ("alize", "al"),
                ("iciti", "ic"),
                ("ical", "ic"),
                ("ful", ""),
                ("ness", ""),
            ),
            0,
        )

    def _step4(self) -> None:
        if self.word.endswith("ion"):
            stem = self.word[:-3]
            if stem.endswith(("s", "t")) and self._measure(stem) > 1:
                self.word = stem
            return
        self._apply(
            (
                ("al", ""),
                ("ance", ""),
                ("ence", ""),
                ("er", ""),
                ("ic", ""),
                ("able", ""),
                ("ible", ""),
                ("ant", ""),
                ("ement", ""),
                ("ment", ""),
                ("ent", ""),
                ("ou", ""),
                ("ism", ""),
                ("ate", ""),
                ("iti", ""),
                ("ous", ""),
                ("ive", ""),
                ("ize", ""),
            ),
            1,
        )

    def _step5(self) -> None:
        if self.word.endswith("e"):
            stem = self.word[:-1]
            m = self._measure(stem)
            if m > 1:
                self.word = stem
            elif m == 1:
                # cvc on the stem, using the stem's own characters
                text = stem
                if not (len(text) >= 3 and text[-1] not in _VOWELS
                        and text[-1] not in "wxy"
                        and text[-2] in _VOWELS
                        and text[-3] not in _VOWELS):
                    self.word = stem
        if self.word.endswith("ll") and self._measure() > 1:
            self.word = self.word[:-1]


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """Cached public stemming helper."""
    return PorterStemmer().stem(word)
