from nfcorpus_ir.models.base import BaseRetriever, Corpus, Queries, Rankings
import snowballstemmer
from nltk.corpus import stopwords
import regex as re
import math

from collections import Counter, defaultdict

nltk.download("stopwords")
ENGLISH_STOP_WORDS = set(stopwords.words("english"))


class Tokenizer:
    def __init__(self, use_stemming: bool = True, remove_stopwords: bool = True):
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self._stemmer = snowballstemmer.stemmer("english")

    def __call__(self, text: str) -> list[str]:
        _token_re = re.compile(r"[a-z0-9]+")
        tokens = _token_re.findall(text.lower())
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
        if self.use_stemming:
            tokens = self._stemmer.stemWords(tokens)
        return tokens


class BM25(BaseRetriever):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = Tokenizer(use_stemming=True, remove_stopwords=True)

    @property
    def name(self) -> str:
        """Unique identifier used for logging and saving run files."""
        return "Okapi BM25"

    def index(self, corpus: Corpus) -> None:
        """Build or load the search index over the document corpus."""
        # corpus is {doc_id: {"title": ..., "text": ...}}

        # inverted index = tok -> [doc_id + tok frequency in doc]
        self.inverted_index: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_lens: dict[str, int] = {}
        self.N = len(corpus)
        total_tokens = 0
        for doc_id, doc in corpus.items():
            full_text = f"{doc.get('title', '')} {doc.get('text', '')}".strip()
            print(full_text)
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

    # def retrieve(self, queries: Queries, top_k: int = 100) -> Rankings:
    #     """Return the top_k scored documents for each query."""
