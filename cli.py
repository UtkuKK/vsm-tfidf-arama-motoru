"""
Komut satırı arama arayüzü.

Kullanım:
    python cli.py "heat transfer in boundary layer"          # tek sorgu
    python cli.py "wing flutter" --scheme lnc.ltc --k 5       # şema ve sonuç sayısı seç
    python cli.py --explain "wing flutter"                    # ilk sonucun skor dökümü
    python cli.py --qid 1 --compare ntn.ntn                    # Cranfield sorgu 1: ltc.ntc ile basit tf·idf yan yana
    python cli.py                                             # etkileşimli mod (çıkış: boş satır)
"""

import argparse
import sys

from vsm import build_engine, load_qrels, load_queries
from vsm.evaluation import ndcg_at_k, precision_at_k


def show(searcher, docs, query, k, explain, relevant=frozenset()):
    results, ms = searcher.timed_search(query, k)
    print(f"\nSorgu : {query}")
    print(f"Şema  : {searcher.scheme}   |   {len(results)} sonuç   |   {ms:.2f} ms\n")
    if not results:
        print("  Eşleşen doküman yok.")
        return
    for rank, r in enumerate(results, 1):
        mark = "*" if r.doc_id in relevant else " "
        print(f"  {rank:>2}.{mark}[doc {r.doc_id:>4}]  skor={r.score:.4f}  {docs[r.doc_id].title[:80]}")
    if explain:
        print(f"\n  1. sonucun skor dökümü (doc {results[0].doc_id}):")
        print(f"  {'terim':<15}{'w(t,q)':>9}{'w(t,d)':>9}{'katkı':>9}")
        for term, qw, dw, c in searcher.explain(query, results[0].doc_id):
            print(f"  {term:<15}{qw:>9.4f}{dw:>9.4f}{c:>9.4f}")
        print(f"  {'toplam':<33}{results[0].score:>9.4f}")


def compare(searcher, index, query, k, scheme_a, scheme_b, relevant):
    """İki şemanın ilk k sonucunu yan yana basar (ilgili dokümanlar * ile işaretli)."""
    cols = {}
    for sc in (scheme_a, scheme_b):
        searcher.set_scheme(sc)
        cols[sc] = [r.doc_id for r in searcher.search(query, k)]
    print(f"\nSorgu : {query}\n")
    print(f"  {'sıra':>4}   {scheme_a + ' (doc, uzunluk)':<26}{scheme_b + ' (doc, uzunluk)':<26}")
    for i in range(k):
        cells = []
        for sc in (scheme_a, scheme_b):
            if i < len(cols[sc]):
                d = cols[sc][i]
                cells.append(f"{d:>5}{'*' if d in relevant else ' '} ({index.doc_len[d]:>3} terim)")
            else:
                cells.append("")
        print(f"  {i + 1:>4}   {cells[0]:<26}{cells[1]:<26}")
    print()
    for sc in (scheme_a, scheme_b):
        ranked = cols[sc]
        avg = sum(index.doc_len[d] for d in ranked) / max(len(ranked), 1)
        line = f"  {sc}: ilk {k} ortalama uzunluk {avg:.0f} terim"
        if relevant:
            line += f", P@{k} = {precision_at_k(ranked, relevant, k):.2f}, nDCG@{k} = {ndcg_at_k(ranked, relevant, k):.3f}"
        print(line)
    if relevant:
        print("  (* = Cranfield etiketlerine göre ilgili)")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu için
    ap = argparse.ArgumentParser(description="VSM / TF-IDF arama motoru (Cranfield)")
    ap.add_argument("query", nargs="?", help="arama sorgusu (boş bırakılırsa etkileşimli mod)")
    ap.add_argument("--scheme", default="ltc.ntc", help="SMART şeması, ör. ltc.ntc, nnc.atc, lnc.ltc, ntn.ntn")
    ap.add_argument("--k", type=int, default=10, help="gösterilecek sonuç sayısı")
    ap.add_argument("--explain", action="store_true", help="ilk sonucun terim bazında skor dökümü")
    ap.add_argument("--compare", metavar="SEMA", help="--scheme ile bu şemanın ilk k sonucunu yan yana göster")
    ap.add_argument("--qid", type=int, help="Cranfield test sorgusu (1-225): ilgili dokümanlar işaretlenir, P@k hesaplanır")
    args = ap.parse_args()

    docs, index, searcher = build_engine(args.scheme)
    print(f"İndeks hazır: {index.n_docs} doküman, {index.vocab_size} terim.")

    relevant = set()
    if args.qid:
        args.query = load_queries()[args.qid]
        relevant = load_qrels().get(args.qid, set())
    if args.query and args.compare:
        compare(searcher, index, args.query, args.k, args.scheme, args.compare, relevant)
        return
    if args.query:
        show(searcher, docs, args.query, args.k, args.explain, relevant)
        return
    while True:
        q = input("\nSorgu (çıkmak için Enter): ").strip()
        if not q:
            break
        show(searcher, docs, q, args.k, args.explain)


if __name__ == "__main__":
    main()
