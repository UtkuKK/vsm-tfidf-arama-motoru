"""
Arama sonuçlarını değerlendirme metrikleri (Hafta 8 konusu).

Hepsi ikili (binary) ilgililik varsayar: bir doküman ya ilgilidir ya değildir.

    Precision@k  : ilk k sonucun kaçı ilgili?            |ilgili ∩ ilk k| / k
    Recall@k     : tüm ilgililerin kaçını ilk k'da bulduk? |ilgili ∩ ilk k| / |ilgili|
    AP           : her ilgili dokümanın bulunduğu sıradaki precision'ların ortalaması
                   (hiç bulunamayan ilgili dokümanlar 0 katkı yapar)
    MAP          : tüm sorguların AP ortalaması
    R-Precision  : ilk R sonuçtaki precision (R = o sorgunun ilgili doküman sayısı)
    nDCG@k       : sıralamaya duyarlı ölçü; üstteki ilgili doküman daha değerli
                   DCG = Σ rel_i / log2(i + 1),  nDCG = DCG / ideal DCG
    MRR@k        : ilk ilgili dokümanın sırasının tersi (1/sıra), sorgular üzerinden ortalama
    S@k          : ilk k'da en az bir ilgili doküman bulunan sorguların oranı
    11 noktalı interpole P-R: recall = 0.0, 0.1, ..., 1.0 seviyelerinde
                   P_interp(r) = max{ P(r') : r' >= r }
"""

from __future__ import annotations

import math

import numpy as np


def precision_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def average_precision(ranked: list[int], relevant: set[int]) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def r_precision(ranked: list[int], relevant: set[int]) -> float:
    r = len(relevant)
    return precision_at_k(ranked, relevant, r) if r else 0.0


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def interpolated_pr(ranked: list[int], relevant: set[int]) -> np.ndarray:
    """11 recall seviyesinde (0.0..1.0) interpole edilmiş precision değerleri."""
    levels = np.linspace(0, 1, 11)
    if not relevant:
        return np.zeros(11)
    precisions, recalls, hits = [], [], 0
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            hits += 1
        precisions.append(hits / i)
        recalls.append(hits / len(relevant))
    precisions, recalls = np.array(precisions), np.array(recalls)
    out = np.zeros(11)
    for j, r in enumerate(levels):
        mask = recalls >= r - 1e-12
        out[j] = precisions[mask].max() if mask.any() else 0.0
    return out


def reciprocal_rank(ranked: list[int], relevant: set[int], k: int | None = None) -> float:
    """İlk ilgili dokümanın sırasının tersi (ilk sırada 1, ikinci sırada 0.5 ...). k verilirse ilk k'ya bakar."""
    for i, d in enumerate(ranked[:k] if k else ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def success_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """İlk k sonuçta en az bir ilgili doküman var mı? (1 / 0)"""
    return 1.0 if any(d in relevant for d in ranked[:k]) else 0.0


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni düzeltmesi: düzeltilmiş p değerlerini girişle aynı sırada döndürür."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(p), np.nan)
    # NaN (test yapılamayan, iki tarafı birebir aynı karşılaştırma) aileye sayılmaz, m'yi büyütmez
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    running = 0.0
    for rank, i in enumerate(valid[np.argsort(p[valid])]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def evaluate_run(run: dict[int, list[int]], qrels: dict[int, set[int]], k: int = 10) -> dict:
    """
    run   : {sorgu_id: [sıralı doc_id listesi]}
    qrels : {sorgu_id: {ilgili doc_id'ler}}
    Sadece qrels'te en az bir ilgili dokümanı olan sorgular değerlendirilir.
    Ortalamaların yanında sorgu bazında AP, P@k ve nDCG@k değerlerini de döndürür
    (eşleştirilmiş istatistik testleri bunlar üzerinden yapılır).
    """
    qids = sorted(q for q in run if qrels.get(q))
    per_query_ap = {q: average_precision(run[q], qrels[q]) for q in qids}
    per_query_p = {q: precision_at_k(run[q], qrels[q], k) for q in qids}
    per_query_ndcg = {q: ndcg_at_k(run[q], qrels[q], k) for q in qids}
    pr = np.mean([interpolated_pr(run[q], qrels[q]) for q in qids], axis=0)
    return {
        "sorgu_sayisi": len(qids),
        f"P@{k}": float(np.mean(list(per_query_p.values()))),
        "P@5": float(np.mean([precision_at_k(run[q], qrels[q], 5) for q in qids])),
        f"R@{k}": float(np.mean([recall_at_k(run[q], qrels[q], k) for q in qids])),
        "R@100": float(np.mean([recall_at_k(run[q], qrels[q], 100) for q in qids])),
        "MAP": float(np.mean(list(per_query_ap.values()))),
        "R-Prec": float(np.mean([r_precision(run[q], qrels[q]) for q in qids])),
        f"nDCG@{k}": float(np.mean(list(per_query_ndcg.values()))),
        f"MRR@{k}": float(np.mean([reciprocal_rank(run[q], qrels[q], k) for q in qids])),
        f"S@{k}": float(np.mean([success_at_k(run[q], qrels[q], k) for q in qids])),
        "per_query_ap": per_query_ap,
        "per_query_p": per_query_p,
        "per_query_ndcg": per_query_ndcg,
        "interp_pr": pr,
    }
