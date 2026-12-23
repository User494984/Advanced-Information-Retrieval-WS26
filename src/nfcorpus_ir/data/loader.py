import nltk
from datasets import load_dataset
from nltk.corpus import stopwords

from nfcorpus_ir.models.base import Corpus, Queries


def load_corpus(split: str = "test"):
    raw_corpus = load_dataset("BeIR/nfcorpus", "corpus", split="corpus")
    corpus: Corpus = {
        row["_id"]: {"title": row["title"], "text": row["text"]} for row in raw_corpus
    }
    raw_queries = load_dataset("BeIR/nfcorpus", "queries", split="queries")
    all_queries: Queries = {row["_id"]: row["text"] for row in raw_queries}

    raw_qrels = load_dataset("BeIR/nfcorpus-qrels", split=split)
    qrels: dict[str, dict[str, int]] = {}
    for row in raw_qrels:
        qid, did, score = str(row["query-id"]), str(row["corpus-id"]), int(row["score"])
        qrels.setdefault(qid, {})[did] = score

    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, queries, qrels


def load_en_stopwords() -> frozenset[str]:
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return frozenset(words)
