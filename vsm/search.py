"""
Vektör Uzay Modeli ile arama.

Akış:
    sorgu metni
      -> ön işleme (dokümanlarla AYNI hat)
      -> {terim: tf}
      -> SMART sorgu üçlüsüne göre ağırlık vektörü (ör. "ntc")
      -> doküman matrisiyle iç çarpım: skor(d) = Σ w(t,q) · w(t,d)
      -> skora göre azalan sırala, ilk K'yı döndür

Hem doküman hem sorgu cosine normalize edildiyse (…c.…c) bu iç çarpım
tam olarak kosinüs benzerliğidir. Normalizasyon kapalıysa skor ham iç çarpımdır.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .index import InvertedIndex, TfidfMatrix
from .weighting import DEFAULT_SLOPE, Scheme, check_slope, dot_product, weigh_vector


@dataclass
class SearchResult:
    doc_id: int
    score: float


class VSMSearcher:
    def __init__(self, index: InvertedIndex, scheme: str = "ltc.ntc", slope: float = DEFAULT_SLOPE):
        self.index = index
        self.slope = DEFAULT_SLOPE
        self._matrices: dict[tuple[str, float | None], TfidfMatrix] = {}   # aynı doküman üçlüsü tekrar hesaplanmasın
        self.set_scheme(scheme, slope)

    def set_scheme(self, scheme: str, slope: float | None = None) -> None:
        """slope verilmezse son kullanılan slope korunur."""
        parsed = Scheme.parse(scheme)
        if slope is not None:
            check_slope(slope)
            self.slope = slope
        self.scheme = parsed
        # slope sadece "u" matrisini değiştirir; diğerlerinde anahtara None yazılır ki slope değişince yeniden kurulmasın
        key = (str(self.scheme.doc), self.slope if self.scheme.doc.norm == "u" else None)
        if key not in self._matrices:
            self._matrices[key] = TfidfMatrix(self.index, self.scheme.doc, self.slope)
        self.tfidf = self._matrices[key]

    def query_weights(self, query: str) -> dict[str, float]:
        counts = Counter(self.index.pre(query))
        return weigh_vector(counts, self.scheme.query, self.index.df, self.index.n_docs)

    def score_all(self, query: str) -> np.ndarray:
        """
        Tüm dokümanların skor dizisi (tfidf.doc_ids sırasıyla).

        M (doküman x terim) seyrek matrisi ile q (sorgu) vektörünün çarpımı M · qᵀ,
        her satır için ayrı bir nokta çarpım demektir: skor(d) = v(d) · v(q).
        1400 nokta çarpımı tek seferde, seyrek matris işlemiyle yapılır.
        """
        qw = self.query_weights(query)
        if not qw:
            return np.zeros(len(self.tfidf.doc_ids))
        q = self.tfidf.query_vector(qw)
        return (self.tfidf.matrix @ q.T).toarray().ravel()

    def similarity(self, query: str, doc_id: int) -> float:
        """Tek bir doküman için skoru açık nokta çarpımıyla hesaplar: v(q) · v(d).
        score_all ile aynı sonucu verir (testlerde doğrulanır); okunabilirlik ve kontrol içindir."""
        return dot_product(self.query_weights(query), self.tfidf.doc_vector(doc_id))

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        scores = self.score_all(query)
        nonzero = np.flatnonzero(scores > 0)
        if nonzero.size == 0:
            return []
        k = min(k, nonzero.size)
        # Sadece ilk k'yı tam sıralamak için argpartition (O(N)) + küçük sort
        top = nonzero[np.argpartition(-scores[nonzero], k - 1)[:k]]
        top = top[np.lexsort((top, -scores[top]))]   # skora göre azalan, eşitlikte doc_id
        return [SearchResult(self.tfidf.doc_ids[i], float(scores[i])) for i in top]

    def timed_search(self, query: str, k: int = 10) -> tuple[list[SearchResult], float]:
        t0 = time.perf_counter()
        res = self.search(query, k)
        return res, (time.perf_counter() - t0) * 1000.0

    def explain(self, query: str, doc_id: int) -> list[tuple[str, float, float, float]]:
        """Bir dokümanın skoruna hangi terimlerin ne kadar katkı verdiğini döndürür.
        [(terim, sorgu_ağırlığı, doküman_ağırlığı, katkı)] - katkıya göre azalan."""
        qw = self.query_weights(query)
        dw = self.tfidf.doc_vector(doc_id)
        out =[(t, qv, dw.get(t, 0.0), qv * dw.get(t, 0.0)) for t, qv in qw.items()]
        return sorted(out, key=lambda x: -x[3])
