import math
import re
from collections import Counter, defaultdict

import snowballstemmer

from nfcorpus_ir.data.loader import load_en_stopwords
from nfcorpus_ir.models.base import BaseRetriever, Corpus, Queries, Rankings


class Tokenizer:
    def __init__(self, use_stemming: bool = True, remove_stopwords: bool = True):
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self._token_re = re.compile(r"[a-z0-9]+")
        self._stopwords = load_en_stopwords() if remove_stopwords else frozenset()
        self._stemmer = snowballstemmer.stemmer("english") if use_stemming else None

    def __call__(self, text: str) -> list[str]:
        tokens = self._token_re.findall(text.lower())
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self._stopwords]
        if self.use_stemming:
            tokens = self._stemmer.stemWords(tokens)
        return tokens


# built using formulas from: https://en.wikipedia.org/wiki/Okapi_BM25
class BM25(BaseRetriever):
    def __init__(self, k_1: float = 1.5, b: float = 0.75) -> None:
        super().__init__()
        self.k_1 = k_1
        self.b = b
        self.tokenizer = Tokenizer(use_stemming=True, remove_stopwords=True)

    @property
    def name(self) -> str:
        """Unique identifier used for logging and saving run files."""
        return "Okapi_BM25"

    def index(self, corpus: Corpus) -> None:
        """Build or load the search index over the document corpus."""

        # inverted index = tok -> [doc_id + tok frequency in doc]
        self.inverted_index: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_lens: dict[str, int] = {}
        self.N = len(corpus)
        total_tokens = 0
        for doc_id, doc in corpus.items():
            full_text = f"{doc.get('title', '')} {doc.get('text', '')}".strip()
            tokens = self.tokenizer(full_text)
            self.doc_lens[doc_id] = len(tokens)
            total_tokens += len(tokens)

            for term, tf in Counter(tokens).items():
                self.inverted_index[term][doc_id] = tf

        self.avgdl = total_tokens / self.N

        # IDF
        self.idf = {
            term: math.log(
                ((self.N - len(occurrences) + 0.5) / (len(occurrences) + 0.5)) + 1
            )
            for term, occurrences in self.inverted_index.items()
        }

    def f(self, keyword: str, doc_id: str):
        return self.inverted_index.get(keyword, {}).get(doc_id, 0)

    def retrieve(
        self,
        queries: Queries,
        top_k: int = 100,
    ) -> Rankings:
        """Return the top_k scored documents for each query."""
        rankings: Rankings = defaultdict(dict)
        for qid, qtext in queries.items():
            query_tokens = set(self.tokenizer(qtext))

            # get all docs containing any query_token, all others are irrelevant
            relevant_docs = set()
            scores = {}
            for token in query_tokens:
                relevant_docs.update(self.inverted_index.get(token, {}).keys())
            for doc in relevant_docs:
                doc_score = 0.0
                doc_len = self.doc_lens.get(doc, 0)
                for token in query_tokens:
                    f = self.f(token, doc)
                    tf_term = (
                        f
                        * (self.k_1 + 1)
                        / (f + self.k_1 * (1 - self.b + self.b * doc_len / self.avgdl))
                    )
                    doc_score += self.idf.get(token, 0) * tf_term
                scores[doc] = doc_score

            top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            rankings[qid] = dict(top_items)
        return rankings
