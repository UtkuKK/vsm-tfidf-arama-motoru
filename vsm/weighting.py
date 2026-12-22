"""
SMART ağırlıklandırma şemaları (Manning, IR kitabı, Bölüm 6.4, Şekil 6.15).

Bir şema "ddd.qqq" şeklinde yazılır: ilk üç harf DOKÜMAN, son üç harf SORGU içindir.
Her üçlünün harfleri sırasıyla:

    1. harf - Terim frekansı (tf) bileşeni
        n (natural)   : tf
        l (logarithm) : 1 + log10(tf)             (tf > 0 ise, yoksa 0)
        a (augmented) : 0.5 + 0.5 * tf / max_tf
        b (boolean)   : 1 (tf > 0 ise)

    2. harf - Doküman frekansı (df / idf) bileşeni
        n (no)        : 1
        t (idf)       : log10(N / df)
        p (prob idf)  : max(0, log10((N - df) / df))

    3. harf - Normalizasyon
        n (none)      : normalizasyon yok
        c (cosine)    : vektörü L2 (Öklid) uzunluğuna böl -> birim vektör
        u (pivoted)   : vektörü (1 - slope) * pivot + slope * |v(d)| değerine böl
                        (Singhal ve ark., 1996). |v(d)| L2 uzunluğu, pivot tüm
                        dokümanların L2 uzunluklarının ortalaması. Sadece doküman tarafında.
                        Not: Manning Şekil 6.15'te "u" pivoted unique (benzersiz terim
                        sayısı) demektir; bu projede "u", L2 uzunluğuna uygulanan pivoted
                        normalizasyon için kullanılır.

Örnek: "ltc.ntc" -> doküman: log tf * idf, cosine norm;  sorgu: ham tf * idf, cosine norm.
       "ltu.ntc" -> doküman: log tf * idf, pivoted norm; sorgu: ham tf * idf, cosine norm.
Kosinüs benzerliği iki birim vektörün iç çarpımıdır: sim(q, d) = v(q) · v(d)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TF_CODES = {"n", "l", "a", "b"}
DF_CODES = {"n", "t", "p"}
NORM_CODES = {"n", "c", "u"}
DOC_ONLY_NORM_CODES = {"u"}
DEFAULT_SLOPE = 0.6


@dataclass(frozen=True)
class Triple:
    tf: str
    df: str
    norm: str

    @classmethod
    def parse(cls, code: str) -> "Triple":
        if len(code) != 3 or code[0] not in TF_CODES or code[1] not in DF_CODES or code[2] not in NORM_CODES:
            raise ValueError(f"Geçersiz SMART kodu: {code!r}")
        return cls(code[0], code[1], code[2])

    def __str__(self) -> str:
        return f"{self.tf}{self.df}{self.norm}"


@dataclass(frozen=True)
class Scheme:
    doc: Triple
    query: Triple

    @classmethod
    def parse(cls, code: str) -> "Scheme":
        parts = code.lower().split(".")
        if len(parts) != 2:
            raise ValueError(f"Geçersiz SMART şeması: {code!r}. Biçim 'ddd.qqq' olmalı (ör. ltc.ntc).")
        d, q = parts
        query = Triple.parse(q)
        if query.norm in DOC_ONLY_NORM_CODES:
            raise ValueError(
                f"Geçersiz SMART şeması: {code!r}. '{query.norm}' (pivoted) normalizasyonu sadece doküman "
                f"tarafında kullanılabilir; sorgu üçlüsünün 3. harfi 'n' veya 'c' olmalı (ör. ltu.ntc)."
            )
        return cls(Triple.parse(d), query)

    def __str__(self) -> str:
        return f"{self.doc}.{self.query}"


def tf_weight(tf: int, code: str, max_tf: int = 1) -> float:
    if tf <= 0:
        return 0.0
    if code == "n":
        return float(tf)
    if code == "l":
        return 1.0 + math.log10(tf)
    if code == "a":
        return 0.5 + 0.5 * tf / max_tf
    if code == "b":
        return 1.0
    raise ValueError(code)


def df_weight(df: int, n_docs: int, code: str) -> float:
    if code == "n":
        return 1.0
    if df <= 0:
        return 0.0
    if code == "t":
        return math.log10(n_docs / df)
    if code == "p":
        return max(0.0, math.log10((n_docs - df) / df)) if df < n_docs else 0.0
    raise ValueError(code)


def dot_product(a: dict[str, float], b: dict[str, float]) -> float:
    """
    İki seyrek vektörün nokta (iç) çarpımı:  a · b = Σ_t a[t] · b[t]
    Sadece iki vektörde de sıfır olmayan terimler katkı verir, bu yüzden
    küçük olan vektörün terimleri üzerinde dönmek yeterlidir.
    İki vektör de L2 ile normalize edildiyse sonuç kosinüs benzerliğidir.
    """
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b[t] for t, w in a.items() if t in b)


def l2_norm(v: dict[str, float]) -> float:
    """Öklid uzunluğu |v| = sqrt(Σ w²)"""
    return math.sqrt(sum(w * w for w in v.values()))


def check_slope(slope: float) -> None:
    if not 0.0 <= slope <= 1.0:
        raise ValueError(f"slope 0 ile 1 arasında olmalı, verilen: {slope}")


def pivoted_divisor(length: float, pivot: float, slope: float) -> float:
    """
    Pivoted normalizasyon böleni:  (1 - slope) * pivot + slope * |v(d)|
    slope = 1 -> |v(d)| (cosine ile aynı);  slope = 0 -> pivot (her dokümana aynı sabit).
    """
    return (1.0 - slope) * pivot + slope * length


def weigh_vector(tf_counts: dict[str, int], triple: Triple, df: dict[str, int], n_docs: int,
                 pivot: float | None = None, slope: float = DEFAULT_SLOPE) -> dict[str, float]:
    """
    Bir doküman ya da sorgunun {terim: tf} sözlüğünü {terim: ağırlık} sözlüğüne çevirir.
    Sözlükte olmayan (df bilinmeyen) terimler atılır, çünkü hiçbir dokümanla eşleşemezler.
    pivot ve slope sadece "u" normalizasyonunda kullanılır.
    """
    max_tf = max(tf_counts.values(), default=1)
    w = {}
    for term, tf in tf_counts.items():
        if term not in df:
            continue
        val = tf_weight(tf, triple.tf, max_tf) * df_weight(df[term], n_docs, triple.df)
        if val != 0.0:
            w[term] = val
    if triple.norm == "c":
        length = l2_norm(w)
        if length > 0:
            w = {t: v / length for t, v in w.items()}
    elif triple.norm == "u":
        if pivot is None:
            raise ValueError("'u' normalizasyonu için pivot (ortalama doküman uzunluğu) verilmeli")
        divisor = pivoted_divisor(l2_norm(w), pivot, slope)
        if divisor > 0:
            w = {t: v / divisor for t, v in w.items()}
    return w
