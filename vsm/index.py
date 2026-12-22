"""
İndeks yapıları.

InvertedIndex
    Klasik ters indeks: her terim için gönderi listesi (postings list) tutar.
        postings["wing"] = [(doc_id, tf), (doc_id, tf), ...]   # doc_id'ye göre sıralı
    Ayrıca df (doküman frekansı) ve doküman uzunlukları buradan çıkar.

TfidfMatrix
    Seçilen SMART doküman üçlüsüne (ör. "ltc") göre her dokümanın ağırlık
    vektörünü hesaplar ve hepsini SEYREK MATRİS (scipy CSR) olarak saklar.
        satır = doküman, sütun = terim, hücre = w(t, d)
    1400 x ~4500'lük matrisin %98,7'si sıfır olduğu için yoğun (dense)
    matris yerine sadece sıfır olmayan değerleri tutan CSR formatı kullanılır.

Not: Ağırlıkların hesabı scikit-learn gibi hazır bir TF-IDF sınıfıyla değil,
weighting.py içindeki formüllerle sıfırdan yapılır. scipy sadece seyrek matrisi
saklamak ve matris-vektör çarpımını hızlı yapmak için kullanılır.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse

from .preprocessing import Preprocessor
from .weighting import DEFAULT_SLOPE, Triple, check_slope, l2_norm, weigh_vector


class InvertedIndex:
    def __init__(self, preprocessor: Preprocessor):
        self.pre = preprocessor
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_tf: dict[int, Counter] = {}       # her dokümanın {terim: tf} sayımı
        self.doc_len: dict[int, int] = {}          # terim (token) sayısı
        self.df: dict[str, int] = {}

    @property
    def n_docs(self) -> int:
        return len(self.doc_tf)

    @property
    def vocab_size(self) -> int:
        return len(self.postings)

    def build(self, docs: dict[int, str]) -> "InvertedIndex":
        """docs: {doc_id: ham metin}"""
        for doc_id in sorted(docs):
            terms = self.pre(docs[doc_id])
            counts = Counter(terms)
            self.doc_tf[doc_id] = counts
            self.doc_len[doc_id] = len(terms)
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((doc_id, tf))
        self.df = {t: len(p) for t, p in self.postings.items()}
        return self

    def stats(self) -> dict:
        lengths = np.array(list(self.doc_len.values()))
        n_postings = sum(len(p) for p in self.postings.values())
        return {
            "dokuman_sayisi": self.n_docs,
            "sozluk_boyutu": self.vocab_size,
            "toplam_token": int(lengths.sum()),
            "gonderi_sayisi": n_postings,
            "ort_dokuman_uzunlugu": float(lengths.mean()),
            "min_dokuman_uzunlugu": int(lengths.min()),
            "max_dokuman_uzunlugu": int(lengths.max()),
        }


class TfidfMatrix:
    """Bir SMART doküman üçlüsü için doküman-terim ağırlık matrisi."""

    def __init__(self, index: InvertedIndex, doc_triple: Triple, slope: float = DEFAULT_SLOPE):
        check_slope(slope)
        self.index = index
        self.triple = doc_triple
        self.slope = slope
        self.terms = sorted(index.postings)                      # sütun sırası
        self.term_col = {t: i for i, t in enumerate(self.terms)}
        self.doc_ids = sorted(index.doc_tf)                      # satır sırası
        self.doc_row = {d: i for i, d in enumerate(self.doc_ids)}
        self.pivot = self._pivot() if doc_triple.norm == "u" else None
        self.matrix = self._build()

    def _pivot(self) -> float:
        """Aynı tf ve df bileşenleriyle, normalizasyonsuz doküman vektörlerinin ortalama L2 uzunluğu."""
        raw = Triple(self.triple.tf, self.triple.df, "n")
        lengths = [l2_norm(weigh_vector(self.index.doc_tf[d], raw, self.index.df, self.index.n_docs))
                   for d in self.doc_ids]
        return sum(lengths) / len(lengths)

    def _build(self) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, doc_id in enumerate(self.doc_ids):
            weights = weigh_vector(self.index.doc_tf[doc_id], self.triple, self.index.df, self.index.n_docs,
                                   pivot=self.pivot, slope=self.slope)
            for term, w in weights.items():
                rows.append(r)
                cols.append(self.term_col[term])
                vals.append(w)
        shape = (len(self.doc_ids), len(self.terms))
        return sparse.csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.float64)

    def sparsity(self) -> float:
        """Matrisin sıfır olan hücre oranı."""
        total = self.matrix.shape[0] * self.matrix.shape[1]
        return 1.0 - self.matrix.nnz / total

    def doc_vector(self, doc_id: int) -> dict[str, float]:
        """Bir dokümanın ağırlık vektörünü matristen {terim: ağırlık} olarak okur."""
        row = self.matrix.getrow(self.doc_row[doc_id])
        return {self.terms[c]: float(v) for c, v in zip(row.indices, row.data)}

    def query_vector(self, weights: dict[str, float]) -> sparse.csr_matrix:
        cols = [self.term_col[t] for t in weights]
        vals = list(weights.values())
        return sparse.csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, len(self.terms)))
