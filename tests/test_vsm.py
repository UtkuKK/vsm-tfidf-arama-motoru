"""
Birim testleri. Çalıştırmak için proje kökünde:  python -m pytest -q   (veya python tests/test_vsm.py)

İlk test, dersin çalışma sorularındaki Problem 3'ün elle çözülmüş sonucunu
kodun da aynı şekilde bulduğunu doğrular.
"""

import contextlib
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vsm.evaluation import (average_precision, interpolated_pr, ndcg_at_k, precision_at_k, r_precision,
                            recall_at_k)
from vsm.index import InvertedIndex
from vsm.preprocessing import Preprocessor
from vsm.search import VSMSearcher
from vsm.weighting import Scheme, df_weight, pivoted_divisor, tf_weight


class SimpleTurkish:
    """Problem 3 için: sadece boşluktan böl, 've' kelimesini at."""
    def __call__(self, text):
        return [t for t in text.lower().split() if t != "ve"]


def test_problem3_ders_ornegi():
    docs = {1: "bilimsel veri bilimsel analiz", 2: "veri analizi ve veri"}
    idx = InvertedIndex(SimpleTurkish()).build(docs)
    s = VSMSearcher(idx, "ntc.ntc")

    assert math.isclose(df_weight(idx.df["bilimsel"], 2, "t"), math.log10(2))
    assert df_weight(idx.df["veri"], 2, "t") == 0.0          # her iki dokümanda var -> idf = 0

    # Doküman A'nın birim vektörü: bilimsel 0.894, analiz 0.447
    row = s.tfidf.matrix.getrow(0)
    w = {s.tfidf.terms[c]: v for c, v in zip(row.indices, row.data)}
    assert round(w["bilimsel"], 3) == 0.894 and round(w["analiz"], 3) == 0.447

    sim = (s.tfidf.matrix.getrow(0) @ s.tfidf.matrix.getrow(1).T).toarray()[0, 0]
    assert sim == 0.0


def test_tf_weights():
    assert tf_weight(0, "l") == 0.0
    assert tf_weight(1, "l") == 1.0
    assert math.isclose(tf_weight(10, "l"), 2.0)
    assert tf_weight(3, "n") == 3.0
    assert tf_weight(2, "a", max_tf=4) == 0.75


def test_scheme_parse():
    s = Scheme.parse("lnc.ltc")
    assert str(s.doc) == "lnc" and str(s.query) == "ltc"


def test_cosine_normalized_vectors_have_unit_length():
    docs = {1: "wing lift wing drag", 2: "lift flow boundary layer", 3: "heat transfer wing"}
    idx = InvertedIndex(Preprocessor()).build(docs)
    s = VSMSearcher(idx, "ltc.ltc")
    norms = (s.tfidf.matrix.multiply(s.tfidf.matrix)).sum(axis=1)
    for n in norms.A1:
        assert math.isclose(n, 1.0, rel_tol=1e-9)
    assert s.search("wing")[0].doc_id in (1, 3)


def test_dot_product_equals_matrix_scores():
    """Kodlama görevi 2: seyrek matris çarpımı M·q, her doküman için açık nokta çarpımıyla aynı olmalı."""
    from vsm import build_engine, load_queries
    _, idx, s = build_engine("ltc.ntc")
    q = load_queries()[1]
    scores = s.score_all(q)
    for row in range(0, idx.n_docs, 97):
        doc_id = s.tfidf.doc_ids[row]
        assert math.isclose(scores[row], s.similarity(q, doc_id), abs_tol=1e-12)


def _independent_scores(idx, query_terms, doc_code, query_code):
    """weighting.py'yi KULLANMADAN, ders kitabındaki formüllerle baştan hesap (bağımsız referans)."""
    from collections import Counter
    N = idx.n_docs

    def vec(counts, code):
        tf_c, df_c, nm = code
        mx = max(counts.values(), default=1)
        v = {}
        for t, tf in counts.items():
            if t not in idx.df:
                continue
            w = {"n": tf, "l": 1 + math.log10(tf), "a": 0.5 + 0.5 * tf / mx}[tf_c]
            w *= {"n": 1.0, "t": math.log10(N / idx.df[t])}[df_c]
            if w:
                v[t] = w
        if nm == "c":
            L = math.sqrt(sum(x * x for x in v.values()))
            v = {t: x / L for t, x in v.items()} if L else v
        return v

    qv = vec(Counter(query_terms), query_code)
    out = {}
    for d, counts in idx.doc_tf.items():
        dv = vec(counts, doc_code)
        out[d] = sum(qv[t] * dv.get(t, 0.0) for t in qv)
    return out


def test_ltc_ntc_and_nnc_atc_match_textbook_formulas():
    """Kodlama görevi 3: SMART şemalarının sonuçları bağımsız hesapla birebir aynı olmalı."""
    from vsm import build_engine, load_queries
    _, idx, s = build_engine("ltc.ntc")
    queries = load_queries()
    for scheme in ["ltc.ntc", "nnc.atc", "ntn.ntn"]:
        s.set_scheme(scheme)
        d, q = scheme.split(".")
        for qid in [1, 2, 50, 100, 225]:
            ref = _independent_scores(idx, idx.pre(queries[qid]), d, q)
            ref_top = sorted((d_ for d_ in ref if ref[d_] > 0), key=lambda d_: (-ref[d_], d_))[:10]
            got = s.search(queries[qid], 10)
            assert [r.doc_id for r in got] == ref_top, (scheme, qid)
            for r in got:
                assert math.isclose(r.score, ref[r.doc_id], rel_tol=1e-9)


def test_pivoted_slope1_equals_ltc():
    """slope = 1 iken bölen |v(d)| olur, yani ltu.ntc ile ltc.ntc aynı skor ve sırayı vermeli."""
    from vsm import build_engine, load_queries
    _, _, s = build_engine("ltc.ntc")
    queries = load_queries()
    for qid in [1, 2, 50, 100, 225]:
        s.set_scheme("ltc.ntc")
        ref = s.search(queries[qid], 20)
        s.set_scheme("ltu.ntc", slope=1.0)
        got = s.search(queries[qid], 20)
        assert [r.doc_id for r in got] == [r.doc_id for r in ref], qid
        for a, b in zip(got, ref):
            assert math.isclose(a.score, b.score, rel_tol=1e-9)


def test_pivoted_slope0_ranks_like_ltn():
    """slope = 0 iken her doküman aynı sabite (pivot) bölünür: ltn.ntc ile aynı sıralama, skorlar 1/pivot katı."""
    from vsm import build_engine, load_queries
    _, _, s = build_engine("ltn.ntc")
    queries = load_queries()
    for qid in [1, 2, 50, 100, 225]:
        s.set_scheme("ltn.ntc")
        ref = s.search(queries[qid], 20)
        s.set_scheme("ltu.ntc", slope=0.0)
        got = s.search(queries[qid], 20)
        assert [r.doc_id for r in got] == [r.doc_id for r in ref], qid
        for a, b in zip(got, ref):
            assert math.isclose(a.score, b.score / s.tfidf.pivot, rel_tol=1e-9)


def test_pivoted_elle_hesap():
    # A: tf(x)=3, tf(y)=4 -> |v(A)| = 5;  B: tf(z)=1 -> |v(B)| = 1;  pivot = (5 + 1) / 2 = 3
    # slope = 0.6:  bölen(A) = 0.4·3 + 0.6·5 = 4.2,  bölen(B) = 0.4·3 + 0.6·1 = 1.8
    docs = {1: "x x x y y y y", 2: "z"}
    idx = InvertedIndex(SimpleTurkish()).build(docs)
    s = VSMSearcher(idx, "nnu.nnn", slope=0.6)
    assert math.isclose(s.tfidf.pivot, 3.0)
    assert math.isclose(pivoted_divisor(5, 3, 0.6), 4.2) and math.isclose(pivoted_divisor(1, 3, 0.6), 1.8)
    a, b = s.tfidf.doc_vector(1), s.tfidf.doc_vector(2)
    assert math.isclose(a["x"], 3 / 4.2) and math.isclose(a["y"], 4 / 4.2)
    assert math.isclose(b["z"], 1 / 1.8)
    assert math.isclose(s.search("x")[0].score, 3 / 4.2)


def test_pivoted_sorguda_kullanilamaz():
    for code in ["ltc.ntu", "ltu.ltu"]:
        try:
            Scheme.parse(code)
        except ValueError as e:
            assert "sadece doküman" in str(e)
        else:
            raise AssertionError(code)
    assert str(Scheme.parse("ltu.ntc").doc) == "ltu"


def test_slope_matris_onbellek_anahtari():
    docs = {1: "x x x y y y y", 2: "z", 3: "x z"}
    idx = InvertedIndex(SimpleTurkish()).build(docs)
    s = VSMSearcher(idx, "ltu.ntc", slope=0.6)
    m06 = s.tfidf
    s.set_scheme("ltu.ntc", slope=0.3)
    assert s.tfidf is not m06 and s.tfidf.slope == 0.3
    s.set_scheme("ltu.ntc", slope=0.6)
    assert s.tfidf is m06
    s.set_scheme("ltc.ntc", slope=0.6)
    ltc = s.tfidf
    s.set_scheme("ltc.ntc", slope=0.3)
    assert s.tfidf is ltc


def _run_cli(*argv):
    """cli.main'i çalıştırır; (çıkış kodu, stdout, stderr) döndürür."""
    import cli
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main(list(argv))
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


def test_cli_gecersiz_argumanlar_kisa_turkce_hata():
    cases = [
        (["--qid", "0"], "--qid 1 ile 225 arasında olmalı"),
        (["--qid", "226"], "--qid 1 ile 225 arasında olmalı"),
        (["--qid", "abc"], "--qid tam sayı olmalı"),
        (["x", "--scheme", "ltc"], "--scheme: Geçersiz SMART şeması"),
        (["x", "--scheme", "xyz.ntc"], "--scheme: Geçersiz SMART kodu"),
        (["x", "--scheme", "ltc.ntu"], "sadece doküman"),
        (["x", "--compare", "abc"], "--compare: Geçersiz SMART şeması"),
        (["x", "--slope", "1.5"], "--slope 0 ile 1 arasında olmalı"),
        (["x", "--slope", "-0.1"], "--slope 0 ile 1 arasında olmalı"),
        (["x", "--slope", "abc"], "--slope sayı olmalı"),
        (["x", "--k", "0"], "--k en az 1 olmalı"),
        (["x", "--k", "-5"], "--k en az 1 olmalı"),
        (["x", "--k", "abc"], "--k tam sayı olmalı"),
    ]
    for argv, expected in cases:
        code, out, err = _run_cli(*argv)
        assert code == 2, argv
        assert err.startswith("Hata: ") and expected in err, (argv, err)
        assert "Traceback" not in err and "usage:" not in err and out == "", (argv, err)


def test_cli_sinirdaki_gecerli_argumanlar():
    code, out, _ = _run_cli("--qid", "225", "--k", "1", "--scheme", "ltu.ntc", "--slope", "0")
    assert code == 0 and "ltu.ntc (slope=0)" in out and "1 sonuç" in out


def test_metrics():
    ranked, rel = [3, 1, 7, 2], {1, 2, 9}
    assert precision_at_k(ranked, rel, 2) == 0.5
    # AP = (1/2 + 2/4) / 3
    assert math.isclose(average_precision(ranked, rel), (0.5 + 0.5) / 3)
    assert math.isclose(ndcg_at_k([1, 2], {1, 2}, 10), 1.0)
    pr = interpolated_pr([1, 5, 2], {1, 2})
    assert pr[0] == 1.0 and math.isclose(pr[10], 2 / 3)
    from vsm.evaluation import reciprocal_rank, success_at_k
    assert reciprocal_rank([5, 7, 1], {1}) == 1 / 3
    assert success_at_k([5, 7, 1], {1}, 2) == 0.0 and success_at_k([5, 7, 1], {1}, 3) == 1.0


def test_recall_at_k():
    # ilk 2 = [1, 5] -> 1 ilgili bulundu, toplam 3 ilgili: 1/3
    assert math.isclose(recall_at_k([1, 5, 2, 9], {1, 2, 9}, 2), 1 / 3)
    assert recall_at_k([1, 5, 2, 9], set(), 2) == 0.0


def test_r_precision():
    # R = 3, ilk 3 = [1, 5, 2] -> 2 ilgili: 2/3
    assert math.isclose(r_precision([1, 5, 2, 9], {1, 2, 9}), 2 / 3)
    assert r_precision([1, 5, 2, 9], set()) == 0.0


def test_holm_adjust():
    from vsm.evaluation import holm_adjust
    # sıralı: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotonluk için 0.06
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert all(math.isclose(a, b) for a, b in zip(adj, [0.03, 0.06, 0.06, 0.02]))
    adj = holm_adjust([0.02, float("nan"), 0.6])
    assert math.isclose(adj[0], 0.04) and math.isnan(adj[1]) and math.isclose(adj[2], 0.6)
    assert holm_adjust([0.5, 0.9]) == [1.0, 1.0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
