from abc import ABC, abstractmethod

Corpus = dict[str, dict[str, str]]
""" Maps docId to {title: text} """

Queries = dict[str, str]
""" Maps queryId to queryText """

Rankings = dict[str, dict[str, float]]
""" Maps queryId to {docId, score}, unsorted """

Qrels = dict[str, dict[str, int]]
""" Maps queryId to {docId, rel} """


class BaseRetriever(ABC):
    """Shared contract for all retrieval models in nfcorpus_ir."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier used for logging and saving run files."""
        ...

    @abstractmethod
    def index(self, corpus: Corpus) -> None:
        """Build or load the search index over the document corpus."""
        ...

    @abstractmethod
    def retrieve(self, queries: Queries, top_k: int = 100) -> Rankings:
        """Return the top_k scored documents for each query."""
        ...
