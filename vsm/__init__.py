"""
VSM Arama Motoru - MTH3190 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği, Proje 3.1

Vektör Uzay Modeli (VSM), TF-IDF ve Kosinüs Benzerliği ile sıralı arama.

Modüller:
    data_loader    : Cranfield koleksiyonunu okur
    preprocessing  : küçük harf, tokenization, stop-word, Porter stemming
    weighting      : SMART ağırlıklandırma şemaları (ltc.ntc, lnc.ltc, ...)
    index          : ters indeks + seyrek TF-IDF matrisi
    search         : sorgu vektörü, skor hesabı, top-K
    evaluation     : P@k, R@k, MAP, R-Prec, nDCG@k, MRR@k, S@k, 11 noktalı P-R, Holm düzeltmesi
"""

from .data_loader import load_documents, load_qrels, load_queries
from .evaluation import evaluate_run
from .index import InvertedIndex, TfidfMatrix
from .preprocessing import Preprocessor
from .search import VSMSearcher
from .weighting import DEFAULT_SLOPE, Scheme

__all__ = [
    "load_documents", "load_queries", "load_qrels", "Preprocessor", "InvertedIndex",
    "TfidfMatrix", "VSMSearcher", "Scheme", "evaluate_run", "build_engine",
]


def build_engine(scheme: str = "ltc.ntc", remove_stopwords: bool = True, stem: bool = True,
                 slope: float = DEFAULT_SLOPE):
    """Kısayol: veriyi yükler, indeksi kurar; (docs, index, searcher) döndürür."""
    docs = load_documents()
    pre = Preprocessor(remove_stopwords=remove_stopwords, stem=stem)
    index = InvertedIndex(pre).build({d: doc.full_text for d, doc in docs.items()})
    return docs, index, VSMSearcher(index, scheme, slope)
