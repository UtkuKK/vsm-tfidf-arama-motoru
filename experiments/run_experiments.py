"""
Tüm deneyleri çalıştırır, tabloları results/ klasörüne (CSV), grafikleri figures/ klasörüne (PNG) yazar.

    python experiments/run_experiments.py

Deneyler:
    D0 - ANA DENEY: ltc.ntc vs basit tf·idf (ntn.ntn), ilk 10 sonuç kalitesi + anlamlılık testi
    D1 - SMART şemaları karşılaştırması (P@5, P@10, R@10, MAP, R-Prec, nDCG@10, MRR@10, S@10, gecikme)
    D2 - L2 (cosine) normalizasyonunun etkisi + doküman uzunluğu adaleti analizi
    D3 - Ön işleme ablasyonu (stop-word / stemming açık-kapalı)
    D4 - 11 noktalı interpole Precision-Recall eğrileri
    D5 - İstatistiksel anlamlılık (sorgu bazında AP, Paired t-test ve Wilcoxon, Holm düzeltmeli)
    D6 - Örnek sorgu: basit tf·idf ile ltc.ntc'nin ilk 10 sonucu; P@10 farkı ltc.ntc lehine ve aleyhine
         en büyük 3'er sorgunun incelemesi
    D7 - Log tf ve L2 normalizasyonunun etkisini ayırma (2x2: ntn.ntc, ltn.ntc, ntc.ntc, ltc.ntc),
         sorgu bazında AP ile anlamlılık testi (Holm düzeltmeli)
    D8 - Pivoted normalizasyon (ltu.ntc, lnu.ltc): slope taraması, 5 katlı çapraz doğrulama ile slope
         seçimi ve seçilen slope'un ltc.ntc, ntc.ntc, lnc.ltc ile karşılaştırılması (Holm düzeltmeli)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from vsm import InvertedIndex, Preprocessor, VSMSearcher, evaluate_run, load_documents, load_qrels, load_queries
from vsm.evaluation import holm_adjust

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

DEPTH = 1000  # MAP için her sorguda ilk 1000 sonuç (koleksiyon 1400 doküman)

SCHEMES = {
    "nnn.nnn": "Ham tf, idf yok, normalizasyon yok",
    "nnc.nnc": "Ham tf, idf yok, cosine",
    "ntn.ntn": "Basit tf·idf (normalizasyonsuz)",
    "ntc.ntc": "tf·idf + cosine",
    "ltn.ltn": "Log tf·idf (normalizasyonsuz)",
    "ltc.ltc": "Log tf·idf + cosine (her iki taraf)",
    "ltc.ntc": "Doküman log tf·idf, sorgu tf·idf, cosine",
    "lnc.ltc": "Doküman log tf (idf yok), sorgu log tf·idf, cosine",
    "nnc.atc": "Doküman ham tf, sorgu augmented tf·idf, cosine",
}
BASELINE = "ntn.ntn"   # "basit tf·idf"
MAIN = "ltc.ntc"       # proje kataloğunda adı geçen şema

D7_SCHEMES = {"ntn.ntc": ("ham", "yok"), "ltn.ntc": ("log", "yok"),
              "ntc.ntc": ("ham", "L2"), "ltc.ntc": ("log", "L2")}
D7_PAIRS = [("ltn.ntc", "ntn.ntc"), ("ntc.ntc", "ntn.ntc"), ("ltc.ntc", "ltn.ntc"), ("ltc.ntc", "ntc.ntc")]
D78_METRICS = ["P@10", "nDCG@10", "MAP"]
PIVOT_SCHEMES = ["ltu.ntc", "lnu.ltc"]
PIVOT_SLOPES = [round(i / 10, 1) for i in range(11)]
PIVOT_COMPARISONS = [("ltu.ntc", "ltc.ntc"), ("ltu.ntc", "ntc.ntc"), ("lnu.ltc", "lnc.ltc")]
PER_QUERY = {"P@10": "per_query_p", "nDCG@10": "per_query_ndcg", "AP": "per_query_ap"}
CV_FOLDS = 5
CV_SEED = 42

# Grafik stili: tüm şekillerde aynı sırayla kullanılan kategorik palet
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def build(remove_stopwords=True, stem=True):
    docs = load_documents()
    pre = Preprocessor(remove_stopwords=remove_stopwords, stem=stem)
    t0 = time.perf_counter()
    idx = InvertedIndex(pre).build({d: doc.full_text for d, doc in docs.items()})
    return docs, idx, (time.perf_counter() - t0) * 1000


def run_scheme(searcher: VSMSearcher, scheme: str, queries: dict[int, str], slope: float | None = None):
    t0 = time.perf_counter()
    searcher.set_scheme(scheme, slope)
    matrix_ms = (time.perf_counter() - t0) * 1000
    run, times = {}, []
    for qid, q in queries.items():
        res, ms = searcher.timed_search(q, DEPTH)
        run[qid] = [r.doc_id for r in res]
        times.append(ms)
    return run, float(np.mean(times)), matrix_ms


def metric_row(name, ev, extra=None):
    row = {"sema": name}
    row.update({k: round(v, 4) for k, v in ev.items() if isinstance(v, float)})
    row["sorgu_sayisi"] = ev["sorgu_sayisi"]
    if extra:
        row.update(extra)
    return row


def fmt_p(p: float) -> float:
    return float(f"{p:.3g}")


def paired_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Eşleştirilmiş t istatistiği, t-testi ve Wilcoxon p değerleri; iki dizi birebir aynıysa test tanımsızdır (NaN)."""
    if np.array_equal(a, b):
        return float("nan"), float("nan"), float("nan")
    t = stats.ttest_rel(a, b)
    return float(t.statistic), float(t.pvalue), float(stats.wilcoxon(a, b).pvalue)


def ap_significance(evals, pairs) -> pd.DataFrame:
    """Sorgu bazında AP üzerinden eşleştirilmiş t-testi ve Wilcoxon (D5 ve D7 tabloları)."""
    rows, t_raw, w_raw = [], [], []
    for a, b in pairs:
        qids = sorted(evals[a]["per_query_ap"])
        x1 = np.array([evals[a]["per_query_ap"][q] for q in qids])
        x2 = np.array([evals[b]["per_query_ap"][q] for q in qids])
        t_stat, t_p, w_p = paired_p(x1, x2)
        t_raw.append(t_p)
        w_raw.append(w_p)
        rows.append({"A": a, "B": b, "MAP_A": round(x1.mean(), 4), "MAP_B": round(x2.mean(), 4),
                     "fark": round(x1.mean() - x2.mean(), 4),
                     "A_daha_iyi_sorgu": int((x1 > x2).sum()), "B_daha_iyi_sorgu": int((x1 < x2).sum()),
                     "esit": int((x1 == x2).sum()),
                     "t_istatistigi": round(t_stat, 3), "t_test_p": fmt_p(t_p), "wilcoxon_p": fmt_p(w_p),
                     "anlamli_(p<0.05)": "evet" if t_p < 0.05 and w_p < 0.05 else "hayır"})
    # Holm ailesi: tablodaki karşılaştırmalar; t-testi ve Wilcoxon kendi ailelerinde ayrı düzeltilir.
    t_holm, w_holm = holm_adjust(t_raw), holm_adjust(w_raw)
    for row, th, wh in zip(rows, t_holm, w_holm):
        row["t_test_p_holm"] = fmt_p(th)
        row["wilcoxon_p_holm"] = fmt_p(wh)
        row["anlamli_holm_(p<0.05)"] = "evet" if th < 0.05 and wh < 0.05 else "hayır"
    return pd.DataFrame(rows)[["A", "B", "MAP_A", "MAP_B", "fark", "A_daha_iyi_sorgu", "B_daha_iyi_sorgu", "esit",
                               "t_istatistigi", "t_test_p", "t_test_p_holm", "wilcoxon_p", "wilcoxon_p_holm",
                               "anlamli_(p<0.05)", "anlamli_holm_(p<0.05)"]]


def length_buckets(idx):
    """Dokümanları uzunluğa göre 5 eşit gruba (quintile) böler; doküman→grup eşlemesini ve grup etiketlerini döndürür."""
    doc_ids = np.array(sorted(idx.doc_len))
    lens = np.array([idx.doc_len[d] for d in doc_ids])
    edges = np.quantile(lens, [0, .2, .4, .6, .8, 1.0])
    bucket = {d: min(int(np.searchsorted(edges, l, side="right")) - 1, 4) for d, l in zip(doc_ids, lens)}
    bucket = {d: max(b, 0) for d, b in bucket.items()}
    labels = [f"{int(edges[i])}-{int(edges[i+1])}" for i in range(5)]
    return bucket, labels


def group_recall10(run, qrels, bucket):
    """Her uzunluk grubundaki ilgili dokümanların ilk 10'a girme oranını (grup bazında Recall@10) döndürür."""
    top10 = {q: set(run[q][:10]) for q in qrels}
    found = np.zeros(5)
    total = np.zeros(5)
    for q in qrels:
        for d in qrels[q]:
            total[bucket[d]] += 1
            found[bucket[d]] += d in top10[q]
    return found / total


def d1_sema_karsilastirma(searcher, queries, qrels):
    """SMART şemalarını tüm metrikler ve gecikme açısından karşılaştırır (D1)."""
    runs, rows, evals = {}, [], {}
    for scheme, desc in SCHEMES.items():
        run, q_ms, m_ms = run_scheme(searcher, scheme, queries)
        ev = evaluate_run(run, qrels)
        runs[scheme], evals[scheme] = run, ev
        rows.append(metric_row(scheme, ev, {"aciklama": desc, "ort_sorgu_ms": round(q_ms, 3),
                                            "matris_kurma_ms": round(m_ms, 1)}))
    d1 = pd.DataFrame(rows)
    d1.to_csv(RESULTS / "d1_sema_karsilastirma.csv", index=False)

    order = d1.sort_values("MAP")["sema"].tolist()
    d1i = d1.set_index("sema").loc[order]
    metrics = ["P@10", "MAP", "nDCG@10"]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = np.arange(len(order))
    h = 0.26
    for i, m in enumerate(metrics):
        ax.barh(y + (i - 1) * h, d1i[m], height=h - 0.03, color=C[i], label=m)
    ax.set_yticks(y, order)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in (MAIN, BASELINE):
            lbl.set_fontweight("bold")
            lbl.set_color(TEXT)
    for i, v in enumerate(d1i["MAP"]):
        ax.text(v + 0.005, y[i], f"{v:.3f}", va="center", fontsize=8, color=TEXT2)
    ax.set_xlabel("Skor (yüksek daha iyi)")
    ax.set_title("D1 - SMART şemalarının arama başarımı (225 sorgu)", loc="left")
    ax.grid(axis="y", visible=False)
    hs, ls = ax.get_legend_handles_labels()
    ax.legend(hs[::-1], ls[::-1], loc="lower right")
    fig.savefig(FIGURES / "d1_sema_karsilastirma.png")
    plt.close(fig)
    return d1, runs, evals


def d0_ana_deney(evals):
    """Ana deney: ltc.ntc ile basit tf·idf'i ilk 10 sonuç kalitesi ve anlamlılık açısından karşılaştırır (D0)."""
    # Proje kataloğundaki deney: "SMART ltc.ntc şeması ile basit tf·idf şemasını ilk 10 sonuç kalitesi
    # açısından karşılaştırmak". Basit tf·idf = ntn.ntn (ham tf × idf, log yok, normalizasyon yok).
    # Bağlam için aynı tabloya ntc.ntc (basit tf·idf + cosine) de eklenir.
    top10_metrics = ["P@5", "P@10", "R@10", "nDCG@10", "MRR@10", "S@10"]
    d0 = []
    for s in [BASELINE, "ntc.ntc", MAIN]:
        row = {"sema": s, "aciklama": SCHEMES[s]}
        row.update({m: round(evals[s][m], 4) for m in top10_metrics})
        d0.append(row)
    d0 = pd.DataFrame(d0)
    d0.to_csv(RESULTS / "d0_ana_deney_ilk10.csv", index=False)

    d0t = []
    qids = sorted(evals[MAIN]["per_query_p"])
    for metric, key in [("P@10", "per_query_p"), ("nDCG@10", "per_query_ndcg"), ("AP", "per_query_ap")]:
        a = np.array([evals[MAIN][key][q] for q in qids])
        b = np.array([evals[BASELINE][key][q] for q in qids])
        t = stats.ttest_rel(a, b)
        wil = stats.wilcoxon(a, b)
        d0t.append({"metrik": metric, f"ort_{MAIN}": round(a.mean(), 4), f"ort_{BASELINE}": round(b.mean(), 4),
                    "fark": round(a.mean() - b.mean(), 4), "goreli_fark_%": round(100 * (a.mean() - b.mean()) / b.mean(), 1),
                    f"{MAIN}_daha_iyi": int((a > b).sum()), f"{BASELINE}_daha_iyi": int((a < b).sum()),
                    "esit": int((a == b).sum()), "t_test_p": float(f"{t.pvalue:.3g}"),
                    "wilcoxon_p": float(f"{wil.pvalue:.3g}"),
                    "anlamli_(p<0.05)": "evet" if t.pvalue < 0.05 and wil.pvalue < 0.05 else "hayır"})
    d0t = pd.DataFrame(d0t)
    d0t.to_csv(RESULTS / "d0_ana_deney_anlamlilik.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(top10_metrics))
    for i, s in enumerate([BASELINE, MAIN]):
        vals = [evals[s][m] for m in top10_metrics]
        ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=[C[1], C[2]][i], label=f"{s}: {SCHEMES[s]}")
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 0.5) * 0.36, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5, color=TEXT2)
    ax.set_xticks(x, top10_metrics)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Skor (yüksek daha iyi)")
    ax.set_title(f"D0 - Ana deney: {MAIN} vs basit tf·idf, ilk 10 sonuç", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(FIGURES / "d0_ana_deney_ilk10.png")
    plt.close(fig)
    return d0, d0t


def d2_uzunluk_adaleti(qrels, idx, runs, evals, bucket, labels):
    """L2 (cosine) normalizasyonunun etkisini ve doküman uzunluğu adaletini inceler (D2)."""
    pairs = [("nnn.nnn", "nnc.nnc"), ("ntn.ntn", "ntc.ntc"), ("ltn.ltn", "ltc.ltc")]
    d2 = []
    for no_norm, norm in pairs:
        a, b = evals[no_norm], evals[norm]
        d2.append({"normalizasyonsuz": no_norm, "cosine": norm,
                   "MAP_normsuz": round(a["MAP"], 4), "MAP_cosine": round(b["MAP"], 4),
                   "P@10_normsuz": round(a["P@10"], 4), "P@10_cosine": round(b["P@10"], 4),
                   "MAP_artis_%": round(100 * (b["MAP"] - a["MAP"]) / a["MAP"], 1)})
    d2 = pd.DataFrame(d2)
    d2.to_csv(RESULTS / "d2_normalizasyon.csv", index=False)

    # Uzunluk adaleti: her uzunluk grubunun "ilgili dokümanlar içindeki payı" ile
    # "ilk 10'a giren dokümanlar içindeki payı"nı kıyasla.
    def share(doc_lists):
        cnt = np.zeros(5)
        for lst in doc_lists:
            for d in lst:
                cnt[bucket[d]] += 1
        return cnt / cnt.sum()

    rel_share = share([qrels[q] for q in qrels])
    d2b = {"uzunluk_grubu": labels, "ilgili_payi": np.round(rel_share, 4)}
    for s in ["ntn.ntn", "ntc.ntc", "ltc.ntc", "lnc.ltc"]:
        d2b[f"ilk10_payi_{s}"] = np.round(share([runs[s][q][:10] for q in qrels]), 4)
    d2b = pd.DataFrame(d2b)
    d2b.to_csv(RESULTS / "d2_uzunluk_adaleti.csv", index=False)

    # Adaletin ikinci ölçüsü: her uzunluk grubundaki İLGİLİ dokümanların ilk 10'a girebilme oranı
    # (grup bazında Recall@10). Adil bir sistemde bu oran gruplar arasında benzer olmalı.
    rel_pairs = [(q, d) for q in qrels for d in qrels[q]]
    d2c = {"uzunluk_grubu": labels,
           "ilgili_cift_sayisi": [sum(1 for _, d in rel_pairs if bucket[d] == b) for b in range(5)]}
    for s in ["ntn.ntn", "ntc.ntc", "ltc.ntc", "lnc.ltc"]:
        d2c[f"recall@10_{s}"] = np.round(group_recall10(runs[s], qrels, bucket), 4)
    d2c = pd.DataFrame(d2c)
    d2c.to_csv(RESULTS / "d2_grup_recall.csv", index=False)

    avg_len = {"koleksiyon_ortalamasi": round(float(np.mean(list(idx.doc_len.values()))), 1),
               "ilgili_dokumanlarin_ortalamasi": round(float(np.mean([idx.doc_len[d] for _, d in rel_pairs])), 1)}
    for s in SCHEMES:
        avg_len[f"ilk10_{s}"] = round(float(np.mean([idx.doc_len[d] for q in qrels for d in runs[s][q][:10]])), 1)
    (RESULTS / "d2_ilk10_ort_uzunluk.json").write_text(json.dumps(avg_len, indent=2, ensure_ascii=False), encoding="utf-8")

    _d2_grafik(d2b, rel_share, labels)
    return d2, d2b, d2c, avg_len


def _d2_grafik(d2b, rel_share, labels):
    """Uzunluk gruplarının ilgili dokümanlardaki ve ilk 10'daki paylarını çizer (D2)."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(5)
    series = [("İlgili dokümanlar (gerçek)", rel_share, TEXT2),
              ("İlk 10 - ntn.ntn (normalizasyonsuz)", d2b["ilk10_payi_ntn.ntn"], C[1]),
              ("İlk 10 - ntc.ntc (cosine)", d2b["ilk10_payi_ntc.ntc"], C[0]),
              ("İlk 10 - ltc.ntc (cosine)", d2b["ilk10_payi_ltc.ntc"], C[2])]
    w = 0.2
    for i, (lab, vals, col) in enumerate(series):
        ax.bar(x + (i - 1.5) * w, np.array(vals) * 100, width=w - 0.02, color=col, label=lab)
    ax.set_xticks(x, [f"{l}\nterim" for l in labels])
    ax.set_ylabel("Pay (%)")
    ax.set_xlabel("Doküman uzunluğu grubu (kısa → uzun)")
    ax.set_title("D2 - Normalizasyon ve doküman uzunluğu: kimler ilk 10'a giriyor?", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(FIGURES / "d2_uzunluk_adaleti.png")
    plt.close(fig)


def d3_on_isleme(queries, qrels):
    """Stop-word temizliği ve stemming adımlarını açıp kapatarak etkilerini ölçer (D3)."""
    d3 = []
    for sw, st in [(False, False), (True, False), (False, True), (True, True)]:
        _, idx3, _ = build(sw, st)
        s3 = VSMSearcher(idx3, MAIN)
        row = {"stopword_temizligi": "evet" if sw else "hayır", "stemming": "evet" if st else "hayır",
               "sozluk_boyutu": idx3.vocab_size, "gonderi_sayisi": idx3.stats()["gonderi_sayisi"]}
        for sch in [MAIN, "lnc.ltc"]:
            run3, _, _ = run_scheme(s3, sch, queries)
            ev3 = evaluate_run(run3, qrels)
            row[f"MAP_{sch}"] = round(ev3["MAP"], 4)
            row[f"P@10_{sch}"] = round(ev3["P@10"], 4)
        d3.append(row)
    d3 = pd.DataFrame(d3)
    d3.to_csv(RESULTS / "d3_on_isleme.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = ["Hiçbiri", "Sadece\nstop-word", "Sadece\nstemming", "Stop-word\n+ stemming"]
    x = np.arange(4)
    ax.bar(x - 0.18, d3[f"MAP_{MAIN}"], width=0.34, color=C[0], label=f"MAP ({MAIN})")
    ax.bar(x + 0.18, d3[f"P@10_{MAIN}"], width=0.34, color=C[1], label=f"P@10 ({MAIN})")
    for i in range(4):
        ax.text(x[i] - 0.18, d3[f"MAP_{MAIN}"][i] + 0.005, f"{d3[f'MAP_{MAIN}'][i]:.3f}",
                ha="center", fontsize=8, color=TEXT2)
        ax.text(x[i] + 0.18, d3[f"P@10_{MAIN}"][i] + 0.005, f"{d3[f'P@10_{MAIN}'][i]:.3f}",
                ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x, names)
    ax.set_ylabel("Skor")
    ax.set_title(f"D3 - Ön işleme adımlarının etkisi ({MAIN})", loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 0.33)
    ax.legend(loc="upper left", ncols=2)
    fig.savefig(FIGURES / "d3_on_isleme.png")
    plt.close(fig)
    return d3


def d4_precision_recall(evals):
    """Seçili şemaların 11 noktalı interpole Precision-Recall eğrilerini çizer ve kaydeder (D4)."""
    pr_schemes = ["nnn.nnn", "ntn.ntn", "ntc.ntc", "ltc.ntc", "lnc.ltc"]
    pr_tab = {"recall": np.round(np.linspace(0, 1, 11), 1)}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, s in enumerate(pr_schemes):
        p = evals[s]["interp_pr"]
        pr_tab[s] = np.round(p, 4)
        ax.plot(pr_tab["recall"], p, color=C[i], lw=2, marker="o", ms=4, label=s)
    ax.set_xlabel("Recall")
    ax.set_ylabel("İnterpole Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("D4 - 11 noktalı interpole Precision-Recall eğrisi", loc="left")
    ax.legend(loc="upper right")
    fig.savefig(FIGURES / "d4_precision_recall.png")
    plt.close(fig)
    pr_tab = pd.DataFrame(pr_tab)
    pr_tab.to_csv(RESULTS / "d4_precision_recall.csv", index=False)
    return pr_tab


def d5_anlamlilik(evals):
    """Şema çiftlerini sorgu bazında AP ile anlamlılık testinden geçirir ve AP farkını çizer (D5)."""
    d5 = ap_significance(evals, [(MAIN, BASELINE), (MAIN, "ntc.ntc"), (MAIN, "lnc.ltc"), ("ntc.ntc", BASELINE),
                                 ("lnc.ltc", "ntc.ntc"), ("lnc.ltc", "nnc.atc")])
    d5.to_csv(RESULTS / "d5_anlamlilik.csv", index=False)

    qids = sorted(evals[MAIN]["per_query_ap"])
    diff = np.sort(np.array([evals[MAIN]["per_query_ap"][q] - evals[BASELINE]["per_query_ap"][q] for q in qids]))[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(len(diff)), diff, width=1.0, color=np.where(diff >= 0, C[0], C[1]))
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Sorgular (farka göre sıralı)")
    ax.set_ylabel(f"AP({MAIN}) − AP({BASELINE})")
    ax.set_title(f"D5 - Sorgu bazında AP farkı: {MAIN} vs {BASELINE}", loc="left")
    ax.grid(axis="x", visible=False)
    ax.text(0.99, 0.95, f"{MAIN} daha iyi: {(diff > 0).sum()} sorgu\n{BASELINE} daha iyi: {(diff < 0).sum()} sorgu",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT)
    fig.savefig(FIGURES / "d5_sorgu_bazinda_fark.png")
    plt.close(fig)
    return d5


def d6_ornek_sorgu(queries, qrels, docs, idx, runs, ex_q=1):
    """Örnek sorguda basit tf·idf ile ltc.ntc'nin ilk 10 sonucunu listeler; tabloyu ve sorgu bilgisini döndürür (D6)."""
    d6 = []
    for s in [BASELINE, MAIN]:
        for rank, did in enumerate(runs[s][ex_q][:10], start=1):
            d6.append({"sema": s, "sira": rank, "doc_id": did, "ilgili": "✓" if did in qrels[ex_q] else "",
                       "uzunluk": idx.doc_len[did], "baslik": docs[did].title[:70]})
    d6 = pd.DataFrame(d6)
    d6.to_csv(RESULTS / "d6_ornek_sorgu.csv", index=False)
    return d6, {"id": ex_q, "metin": queries[ex_q], "ilgili_sayisi": len(qrels[ex_q])}


def d6_sorgu_incelemesi(queries, qrels, idx, runs, evals, n=3):
    a, b = MAIN, BASELINE
    qids = sorted(evals[a]["per_query_p"])
    dp = {q: round(evals[a]["per_query_p"][q] - evals[b]["per_query_p"][q], 4) for q in qids}
    da = {q: evals[a]["per_query_ap"][q] - evals[b]["per_query_ap"][q] for q in qids}
    # Eşitlikte AP farkı (aynı yönde) büyük olan, o da eşitse küçük sorgu numarası
    lehine = sorted((q for q in qids if dp[q] > 0), key=lambda q: (-dp[q], -da[q], q))[:n]
    aleyhine = sorted((q for q in qids if dp[q] < 0), key=lambda q: (dp[q], da[q], q))[:n]

    def avg_len(doc_ids):
        return round(float(np.mean([idx.doc_len[d] for d in doc_ids])), 1)

    rows = []
    for q in lehine + aleyhine:
        row = {"sorgu_no": q, "sorgu": " ".join(queries[q].split()), "ilgili_sayisi": len(qrels[q])}
        row.update({f"P@10_{s}": round(evals[s]["per_query_p"][q], 4) for s in (a, b)})
        row.update({f"AP_{s}": round(evals[s]["per_query_ap"][q], 4) for s in (a, b)})
        row.update({f"ilk10_ort_uzunluk_{s}": avg_len(runs[s][q][:10]) for s in (a, b)})
        row["ilgili_ort_uzunluk"] = avg_len(qrels[q])
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "d6_sorgu_incelemesi.csv", index=False)
    return tab


def d7_logtf_l2(searcher, queries, qrels, evals):
    rows, d7_evals = [], {}
    for s, (tf, norm) in D7_SCHEMES.items():
        ev = evals[s] if s in evals else evaluate_run(run_scheme(searcher, s, queries)[0], qrels)
        d7_evals[s] = ev
        rows.append({"sema": s, "tf": tf, "dokuman_L2": norm, **{m: round(ev[m], 4) for m in D78_METRICS}})
    d7 = pd.DataFrame(rows)
    d7.to_csv(RESULTS / "d7_logtf_l2.csv", index=False)
    d7_sig = ap_significance(d7_evals, D7_PAIRS)
    d7_sig.to_csv(RESULTS / "d7_anlamlilik.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    x = np.arange(2)
    for ax, m in zip(axes, D78_METRICS):
        for i, (norm, col) in enumerate([("yok", C[1]), ("L2", C[0])]):
            vals = [d7[(d7["tf"] == tf) & (d7["dokuman_L2"] == norm)][m].iloc[0] for tf in ["ham", "log"]]
            ax.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=col, label=f"Doküman L2: {norm}")
            for xi, v in zip(x, vals):
                ax.text(xi + (i - 0.5) * 0.36, v + 0.004, f"{v:.3f}", ha="center", fontsize=8, color=TEXT2)
        ax.set_xticks(x, ["ham tf", "log tf"])
        ax.set_ylim(0, d7[m].max() * 1.25)
        ax.set_title(m, loc="left", fontsize=10.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Skor (yüksek daha iyi)")
    axes[0].legend(loc="upper left", fontsize=8.5, ncols=2)
    fig.suptitle("D7 - Log tf ve doküman L2 normalizasyonunun ayrı etkisi (sorgu: ntc, 225 sorgu)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "d7_logtf_l2.png")
    plt.close(fig)
    return d7, d7_sig


def d8_pivoted(searcher, queries, qrels, evals, bucket):
    per_slope, rows = {}, []
    for s in PIVOT_SCHEMES:
        for slope in PIVOT_SLOPES:
            run, _, _ = run_scheme(searcher, s, queries, slope)
            ev = evaluate_run(run, qrels)
            per_slope[s, slope] = ev
            gr = group_recall10(run, qrels, bucket)
            rows.append({"sema": s, "slope": slope, **{m: round(ev[m], 4) for m in D78_METRICS},
                         "grup_recall@10_min": round(float(gr.min()), 4),
                         "grup_recall@10_max": round(float(gr.max()), 4),
                         "recall@10_orani_max/min": round(float(gr.max() / gr.min()), 2)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RESULTS / "d8_pivoted_slope.csv", index=False)

    # Slope, test katındaki sorgular görülmeden yalnızca eğitim katlarının MAP'ine göre seçilir;
    # her sorgunun raporlanan değeri, o sorguyu içermeyen katlarda seçilmiş slope ile elde edilir.
    qids = sorted(evals[MAIN]["per_query_ap"])
    perm = np.random.default_rng(CV_SEED).permutation(qids)
    folds = [sorted(int(q) for q in f) for f in np.array_split(perm, CV_FOLDS)]
    cv = {s: {m: {} for m in PER_QUERY} for s in PIVOT_SCHEMES}
    cv_rows = []
    for s in PIVOT_SCHEMES:
        for k, test in enumerate(folds, start=1):
            test_set = set(test)
            train = [q for q in qids if q not in test_set]
            train_map = [np.mean([per_slope[s, sl]["per_query_ap"][q] for q in train]) for sl in PIVOT_SLOPES]
            # Eğitim MAP'i eşitse argmax ilk (en küçük) slope'u seçer
            best = PIVOT_SLOPES[int(np.argmax(train_map))]
            ev = per_slope[s, best]
            for m, key in PER_QUERY.items():
                cv[s][m].update({q: ev[key][q] for q in test})
            cv_rows.append({"kat": k, "sema": s, "egitim_sorgu": len(train), "test_sorgu": len(test),
                            "secilen_slope": best, "egitim_MAP": round(float(max(train_map)), 4),
                            "test_MAP": round(float(np.mean([ev["per_query_ap"][q] for q in test])), 4)})
    cv_tab = pd.DataFrame(cv_rows)
    cv_tab.to_csv(RESULTS / "d8_cv_secilen_slope.csv", index=False)

    rows, t_raw, w_raw = [], [], []
    for a, b in PIVOT_COMPARISONS:
        for m, key in PER_QUERY.items():
            x1 = np.array([cv[a][m][q] for q in qids])
            x2 = np.array([evals[b][key][q] for q in qids])
            _, t_p, w_p = paired_p(x1, x2)
            t_raw.append(t_p)
            w_raw.append(w_p)
            rows.append({"A": f"{a} (CV)", "B": b, "metrik": m, "ort_A": round(x1.mean(), 4),
                         "ort_B": round(x2.mean(), 4), "fark": round(x1.mean() - x2.mean(), 4),
                         "A_daha_iyi_sorgu": int((x1 > x2).sum()), "B_daha_iyi_sorgu": int((x1 < x2).sum()),
                         "esit": int((x1 == x2).sum())})
    # Holm ailesi: D8'deki 9 karşılaştırma (3 çift x 3 metrik); t-testi ve Wilcoxon aynı hipotezin
    # iki alternatif testi olduğundan her biri kendi 9'luk ailesinde ayrı düzeltilir.
    t_holm, w_holm = holm_adjust(t_raw), holm_adjust(w_raw)
    for row, tp, th, wp, wh in zip(rows, t_raw, t_holm, w_raw, w_holm):
        row.update({"t_test_p": fmt_p(tp), "t_test_p_holm": fmt_p(th), "wilcoxon_p": fmt_p(wp),
                    "wilcoxon_p_holm": fmt_p(wh),
                    "anlamli_holm_(p<0.05)": "evet" if th < 0.05 and wh < 0.05 else "hayır"})
    comp = pd.DataFrame(rows)
    comp.to_csv(RESULTS / "d8_cv_anlamlilik.csv", index=False)

    _d8_grafik(sweep)
    return sweep, cv_tab, comp


def _d8_grafik(sweep):
    """Pivoted şemaların slope taramasındaki metrik ve grup Recall@10 oranı eğrilerini çizer (D8)."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.6), sharex=True)
    panels = [(m, m) for m in D78_METRICS] + [("recall@10_orani_max/min", "Grup Recall@10 oranı (en yüksek / en düşük)")]
    for ax, (col, title) in zip(axes.ravel(), panels):
        for i, s in enumerate(PIVOT_SCHEMES):
            sub = sweep[sweep["sema"] == s]
            ax.plot(sub["slope"], sub[col], color=C[i], lw=2, marker="o", ms=4, label=s)
        ax.set_title(title, loc="left", fontsize=10.5)
    axes[1, 1].axhline(1.0, color=TEXT2, lw=0.8, ls="--")
    for ax in axes[1]:
        ax.set_xlabel("slope (0 = normalizasyonsuz sıralama, 1 = cosine)")
        ax.set_xticks(PIVOT_SLOPES)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("D8 - Pivoted normalizasyon: slope taraması (225 sorgu)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES / "d8_pivoted_slope.png")
    plt.close(fig)


def print_results(d0, d0t, d1, d2, d2b, d2c, avg_len, d3, d5, d6, d6_inceleme, d7, d7_sig,
                  d8_sweep, d8_cv, d8_comp, summary):
    """Deney tablolarını ve özeti konsola yazdırır."""
    pd.set_option("display.width", 200)
    print("=== D0 ana deney ===")
    print(d0.to_string(index=False))
    print(d0t.to_string(index=False))
    print("=== D1 ===")
    print(d1[["sema", "P@5", "P@10", "R@10", "MAP", "R-Prec", "nDCG@10", "MRR@10", "S@10", "ort_sorgu_ms"]].to_string(index=False))
    print(d2.to_string(index=False))
    print(d2b.to_string(index=False))
    print(d2c.to_string(index=False))
    print(json.dumps(avg_len, indent=1))
    print(d3.to_string(index=False))
    print(d5.to_string(index=False))
    print(d6.to_string(index=False))
    print(d6_inceleme.to_string(index=False))
    print("=== D7 ===")
    print(d7.to_string(index=False))
    print(d7_sig.to_string(index=False))
    print("=== D8 ===")
    print(d8_sweep.to_string(index=False))
    print(d8_cv.to_string(index=False))
    print(d8_comp.to_string(index=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))


def main():
    """Veriyi yükler, deneyleri sırayla çalıştırır, özeti kaydeder ve sonuçları konsola yazdırır."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu için
    queries, qrels = load_queries(), load_qrels()
    docs, idx, build_ms = build()
    searcher = VSMSearcher(idx, MAIN)
    summary = {"indeks": idx.stats(), "indeks_kurma_ms": round(build_ms, 1)}

    d1, runs, evals = d1_sema_karsilastirma(searcher, queries, qrels)
    searcher.set_scheme(MAIN)
    summary["seyreklik_orani"] = round(searcher.tfidf.sparsity(), 4)
    summary["matris_boyutu"] = list(searcher.tfidf.matrix.shape)
    d0, d0t = d0_ana_deney(evals)
    bucket, labels = length_buckets(idx)
    d2, d2b, d2c, avg_len = d2_uzunluk_adaleti(qrels, idx, runs, evals, bucket, labels)
    d3 = d3_on_isleme(queries, qrels)
    d4_precision_recall(evals)
    d5 = d5_anlamlilik(evals)
    d6, summary["ornek_sorgu"] = d6_ornek_sorgu(queries, qrels, docs, idx, runs)
    d6_inceleme = d6_sorgu_incelemesi(queries, qrels, idx, runs, evals)
    d7, d7_sig = d7_logtf_l2(searcher, queries, qrels, evals)
    d8_sweep, d8_cv, d8_comp = d8_pivoted(searcher, queries, qrels, evals, bucket)
    searcher.set_scheme(MAIN)

    summary["en_iyi_sema_MAP"] = d1.sort_values("MAP", ascending=False).iloc[0]["sema"]
    (RESULTS / "ozet.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_results(d0, d0t, d1, d2, d2b, d2c, avg_len, d3, d5, d6, d6_inceleme, d7, d7_sig,
                  d8_sweep, d8_cv, d8_comp, summary)


if __name__ == "__main__":
    main()
