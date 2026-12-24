"""
Streamlit web arayüzü.

    python -m streamlit run app.py

Tarayıcıda açılan sayfada sorgu yazılır, SMART şeması seçilir, sonuçlar skorlarıyla listelenir.
Bir Cranfield sorgusu seçilirse ilgili dokümanlar işaretlenir ve P@10 / AP anında hesaplanır.
"""

import re
from pathlib import Path

import pandas as pd
import streamlit as st

from vsm import build_engine, load_qrels, load_queries
from vsm.evaluation import average_precision, ndcg_at_k, precision_at_k
from vsm.weighting import DEFAULT_SLOPE, Scheme

SCHEMES = ["lnc.ltc", "nnc.atc", "ntc.ntc", "ltc.ntc", "ltc.ltc", "ltn.ltn", "nnc.nnc", "ntn.ntn", "nnn.nnn",
           "ltu.ntc", "lnu.ltc"]

st.set_page_config(page_title="VSM Arama Motoru", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="İndeks kuruluyor...")
def engine():
    return build_engine("lnc.ltc")


@st.cache_data
def test_data():
    return load_queries(), load_qrels()


def highlight(text: str, query_terms: list[str], stem) -> str:
    """Sorgu terimleriyle aynı köke inen kelimeleri kalın yazar (basit snippet vurgusu)."""
    def repl(m):
        w = m.group(0)
        return f"**{w}**" if stem(w.lower()) in query_terms else w
    return re.sub(r"[A-Za-z]+", repl, text)


docs, index, searcher = engine()
queries, qrels = test_data()

st.title("🔎 VSM / TF-IDF Arama Motoru")
st.markdown(f"Cranfield koleksiyonu · {index.n_docs} doküman · {index.vocab_size} terim · "
            "Vektör Uzay Modeli + SMART ağırlıklandırma + kosinüs benzerliği")
st.markdown("Dokümanlar Cranfield koleksiyonunun orijinal İngilizce metinleridir; sorguyu İngilizce yazın.")

RESULTS = Path(__file__).resolve().parent / "results"
stem = index.pre._stem if index.pre.stem else (lambda w: w)

with st.sidebar:
    st.header("Ayarlar")
    k = st.slider("Sonuç sayısı", 5, 50, 10)
    st.divider()
    st.subheader("Test sorgusu (isteğe bağlı)")
    test_qid = st.selectbox("Cranfield sorgusu", [None] + list(queries), key="test_qid",
                            format_func=lambda q: "— serbest arama —" if q is None else f"{q}: {queries[q][:45]}...",
                            help="Seçilirse ilgili dokümanlar ✅ ile işaretlenir ve P@k, nDCG@k, AP hesaplanır.")
    st.divider()
    st.subheader("SMART kodu")
    st.markdown("`ddd.qqq` = doküman.sorgu\n\n"
                "**1. harf (tf)**  \nn=ham, l=1+log10(tf), a=augmented\n\n"
                "**2. harf (idf)**  \nn=yok, t=log10(N/df)\n\n"
                "**3. harf (norm)**  \nn=yok, c=L2 (cosine), u=pivoted (sadece doküman)")

default_q = queries[test_qid] if test_qid else "heat transfer in hypersonic boundary layer"
query = st.text_input("Sorgu", value=default_q)
relevant = qrels.get(test_qid, set()) if test_qid else set()


def slope_input(schemes: list[str], key: str) -> float:
    """Seçili şemalardan biri pivoted ("u") ise slope kaydırıcısını gösterir."""
    if not any(Scheme.parse(sc).doc.norm == "u" for sc in schemes):
        return DEFAULT_SLOPE
    return st.slider("Slope (pivoted normalizasyon)", 0.0, 1.0, DEFAULT_SLOPE, 0.05, key=key,
                     help="Bölen = (1 - slope) · pivot + slope · |v(d)|. "
                          "slope = 1 cosine ile aynı; küçüldükçe uzun dokümanlar öne çıkar.")


def load_demo():
    """Karşılaştırma demosunun ayarları."""
    st.session_state["test_qid"] = 67
    st.session_state["sa"] = "ltc.ntc"
    st.session_state["sb"] = "ntn.ntn"


def quality(scheme_code: str) -> dict:
    """Seçili test sorgusu için ilk k kalitesi."""
    searcher.set_scheme(scheme_code)
    ranked = [r.doc_id for r in searcher.search(query, 1000)]
    return {f"P@{k}": precision_at_k(ranked, relevant, k), f"nDCG@{k}": ndcg_at_k(ranked, relevant, k),
            "AP": average_precision(ranked, relevant)}


def result_card(rank, r, scheme_code, compact=False):
    d = docs[r.doc_id]
    mark = " ✅" if r.doc_id in relevant else ""
    with st.container(border=True):
        st.markdown(f"**{rank}. {d.title.capitalize()}**{mark}  \n"
                    f"doc {r.doc_id} · {index.doc_len[r.doc_id]} terim · skor **{r.score:.4f}**")
        if not compact:
            body = d.text[len(d.title):].strip() if d.text.startswith(d.title) else d.text
            st.markdown(highlight(body[:400] + ("..." if len(body) > 400 else ""), q_terms, stem))
            with st.expander("Skor dökümü (nokta çarpım terim terim)"):
                searcher.set_scheme(scheme_code)
                rows = searcher.explain(query, r.doc_id)
                st.dataframe(pd.DataFrame(rows, columns=["terim", "w(t,q)", "w(t,d)", "katkı"]).round(4),
                             hide_index=True)


st.html("""<style>
.stTabs [role="tablist"] { gap: 12px; border-bottom: none; }
.stTabs [role="tab"] { background: #FFFFFF; border: 2px solid #94A3B8; border-radius: 999px; padding: 5px 14px; height: auto; }
.stTabs [role="tab"] p { font-size: 1rem; font-weight: 600; }
.stTabs [role="tab"][aria-selected="true"] { background: #DDF1EE; border-color: #0F766E; }
.stTabs [role="tab"][aria-selected="true"] p { color: #0F766E; }
.stTabs [role="tablist"]::after, .stTabs .react-aria-SelectionIndicator { display: none; }
</style>""")
tab_search, tab_compare, tab_report = st.tabs([":material/search: Arama", ":material/compare_arrows: Şema karşılaştırma",
                                               ":material/bar_chart: Deney sonuçları"])

with tab_search:
    scheme = st.selectbox("SMART şeması (doküman.sorgu)", SCHEMES, index=SCHEMES.index("ltc.ntc"))
    slope = slope_input([scheme], key="slope_search")
    if query:
        searcher.set_scheme(scheme, slope)
        results, ms = searcher.timed_search(query, k)
        q_terms = list(searcher.query_weights(query))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sonuç", len(results))
        c2.metric("Süre", f"{ms:.2f} ms")
        c3.metric("Sorgu terimleri", len(q_terms))
        if relevant:
            qa = quality(scheme)
            c4.metric(f"P@{k} / AP", f"{qa[f'P@{k}']:.2f} / {qa['AP']:.3f}")
        st.markdown("**İşlenmiş sorgu terimleri:** " + ", ".join(f"`{t}`" for t in q_terms))
        for rank, r in enumerate(results, 1):
            result_card(rank, r, scheme)

with tab_compare:
    st.markdown("Aynı sorgunun ilk sonuçları iki şemayla yan yana. Varsayılan: projenin ana deneyi, "
                "**ltc.ntc** ile **basit tf·idf** (ntn.ntn: ham tf × idf, normalizasyon yok).")
    st.button("Örnek demo: Cranfield sorgu 67", on_click=load_demo, type="primary",
              help="Soldaki menüde Cranfield sorgu 67'yi seçer, şemaları ltc.ntc ve ntn.ntn yapar.")
    a_col, b_col = st.columns(2)
    # Varsayılanlar index= yerine session_state ile verilir; demo butonu bu anahtarları değiştirince Streamlit uyarı vermesin
    st.session_state.setdefault("sa", "ltc.ntc")
    st.session_state.setdefault("sb", "ntn.ntn")
    scheme_a = a_col.selectbox("Sol şema", SCHEMES, key="sa")
    scheme_b = b_col.selectbox("Sağ şema", SCHEMES, key="sb")
    slope_cmp = slope_input([scheme_a, scheme_b], key="slope_compare")
    if query:
        q_terms = list(searcher.query_weights(query))
        for col, sc in [(a_col, scheme_a), (b_col, scheme_b)]:
            with col:
                searcher.set_scheme(sc, slope_cmp)
                res = searcher.search(query, k)
                avg = sum(index.doc_len[r.doc_id] for r in res) / max(len(res), 1)
                m1, m2 = st.columns(2)
                m1.metric("İlk k ort. uzunluk", f"{avg:.0f} terim")
                if relevant:
                    qa = quality(sc)
                    m2.metric(f"P@{k} / nDCG@{k}", f"{qa[f'P@{k}']:.2f} / {qa[f'nDCG@{k}']:.2f}")
                for rank, r in enumerate(res, 1):
                    result_card(rank, r, sc, compact=True)
        if not relevant:
            st.info("Kalite ölçüleri için soldaki menüden bir Cranfield sorgusu seç.")

with tab_report:
    st.info("Bu sekmedeki sonuçlar 225 test sorgusunun tamamıyla önceden hesaplanmıştır; soldaki ayarlardan etkilenmez.")
    st.markdown("`python experiments/run_experiments.py` çıktıları (225 sorgu).")
    sections = [
        ([("Ana deney: ltc.ntc vs basit tf·idf, ilk 10", "d0_ana_deney_ilk10.csv"),
          ("Ana deney: anlamlılık testleri", "d0_ana_deney_anlamlilik.csv"),
          ("Tüm SMART şemaları", "d1_sema_karsilastirma.csv"),
          ("Uzunluk gruplarına göre ilgili dokümanların Recall@10 değeri", "d2_grup_recall.csv")],
         "d2_uzunluk_adaleti.png"),
        ([("Log tf ve doküman L2 normalizasyonunun ayrı etkisi", "d7_logtf_l2.csv"),
          ("Pivoted normalizasyon: slope taraması", "d8_pivoted_slope.csv"),
          ("Pivoted normalizasyon: çapraz doğrulanmış slope ile karşılaştırma", "d8_cv_anlamlilik.csv")],
         "d8_pivoted_slope.png"),
    ]
    for files, fig_name in sections:
        for title, fname in files:
            path = RESULTS / fname
            if path.exists():
                st.subheader(title)
                st.dataframe(pd.read_csv(path), hide_index=True)
        fig = RESULTS.parent / "figures" / fig_name
        if fig.exists():
            st.image(str(fig))
