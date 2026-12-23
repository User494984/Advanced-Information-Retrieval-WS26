from nfcorpus_ir.models.base import Qrels, Rankings


def ndcg_at_k(rankings: Rankings, qrels: Qrels, k: int = 10) -> dict[str, float]:
    """Returns {query_id: ndcg@k} for every query in qrels."""
    return {}
