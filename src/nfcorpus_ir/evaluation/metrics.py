from math import log2

from nfcorpus_ir.models.base import Qrels, Rankings


def dcg(relevances: list[int], k: int) -> float:
    """Computes discounted cumulative gain at cutoff k"""
    score = 0.0
    for i, rel in enumerate(relevances[:k], start=1):
        score += rel / log2(i + 1)
    return score


def ndcg_at_k(rankings: Rankings, qrels: Qrels, k: int = 10) -> dict[str, float]:
    """Returns {query_id: ndcg@k} for every query in qrels."""

    scores: dict[str, float] = {}
    for qid, relevant_docs in qrels.items():
        retr_docs = rankings.get(qid, {})
        ranked_doc_ids = sorted(retr_docs, key=retr_docs.get, reverse=True)[:k]

        actual_rels = [relevant_docs.get(doc_id, 0) for doc_id in ranked_doc_ids]
        ideal_rels = sorted(relevant_docs.values(), reverse=True)[:k]

        idcg = dcg(ideal_rels, k)
        scores[qid] = dcg(actual_rels, k) / idcg if idcg > 0 else 0.0

    return scores
