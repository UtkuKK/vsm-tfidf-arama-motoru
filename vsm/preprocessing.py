"""
Metin ön işleme hattı (preprocessing pipeline).

Adımlar (derste anlatılan sırayla):
    1. Case-folding      : tüm harfleri küçük harfe çevir
    2. Tokenization      : RegEx ile harf/rakam dizilerini ayır, noktalamayı at
    3. Stop-word temizliği: anlam taşımayan sık kelimeleri (the, of, and...) at
    4. Stemming          : Porter Stemmer ile kelimeleri köküne indir
                           (operating, operational -> oper)

Her adım parametre ile açılıp kapatılabilir; böylece deneylerde
stemming ve stop-word temizliğinin etkisini ayrı ayrı ölçebiliyoruz.
"""

from __future__ import annotations

import re

from nltk.stem import PorterStemmer

# Standart İngilizce stop-word listesi (SMART / NLTK listelerinin ortak çekirdeği).
# NLTK'nin stopwords korpusu ayrıca indirme gerektirdiği için liste burada sabit tutuldu.
STOP_WORDS = frozenset("""
a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers herself him himself his how i if in
into is it its itself just me more most my myself no nor not now of off on once only or
other our ours ourselves out over own same she should so some such than that the their
theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your yours
yourself yourselves also may might must shall upon thus within without however whether
""".split())

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class Preprocessor:
    """Ham metni terim listesine çeviren sınıf."""

    def __init__(self, remove_stopwords: bool = True, stem: bool = True, min_len: int = 2):
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.min_len = min_len
        self._stemmer = PorterStemmer() if stem else None
        self._cache: dict[str, str] = {}  # aynı kelimeyi tekrar tekrar stem'lememek için

    def _stem(self, token: str) -> str:
        if token not in self._cache:
            self._cache[token] = self._stemmer.stem(token)
        return self._cache[token]

    def __call__(self, text: str) -> list[str]:
        tokens = TOKEN_PATTERN.findall(text.lower())          # 1 + 2: case-folding, tokenization
        out = []
        for tok in tokens:
            if len(tok) < self.min_len:                         # tek harfli gürültüyü at
                continue
            if self.remove_stopwords and tok in STOP_WORDS:     # 3: stop-word
                continue
            out.append(self._stem(tok) if self.stem else tok)   # 4: stemming
        return out

    def describe(self) -> str:
        parts = ["lowercase", "regex-token"]
        if self.remove_stopwords:
            parts.append("stopword")
        if self.stem:
            parts.append("porter")
        return "+".join(parts)
