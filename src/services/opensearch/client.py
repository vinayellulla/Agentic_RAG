"""Unified OpenSearch client supporting both simple BM25 and hybrid search."""


import logging
from typing import Any, Dict, List, Optional

from opensearchpy import OpenSearch, helpers
from opensearchpy.exceptions import OpenSearchException, RequestError

from src.config import Settings
from src.models.paper import Paper

from .index_config import ARXIV_PAPERS_MAPPING
from .index_config_hybrid import ARXIV_PAPERS_CHUNKS_MAPPING, HYBRID_RRF_PIPELINE
from .query_builder import QueryBuilder

logger = logging.getLogger(__name__)

HYBRID_CANDIDATES = 100


class OpenSearchClient:
    """OpenSearch client supporting BM25 and hybrid search with native RRF."""

    def __init__(self, host: str, settings: Settings):
        self.host = host
        self.settings = settings
        self.papers_index = settings.opensearch.index_name  # whole papers
        self.index_name = f"{settings.opensearch.index_name}-{settings.opensearch.chunk_index_suffix}"

        self.client = OpenSearch(
            hosts=[host],
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False,

        )
        logger.info(f"OpenSearch client initialized with host: {host}")

    def health_check(self) -> bool:
        """Check if OpenSearch cluster is healthy."""
        try:
            health = self.client.cluster.health()
            return health["status"] in ["green", "yellow"]
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics for the hybrid index."""

        try:
            if not self.client.indices.exists(index=self.index_name):
                return {"index_name":self.index_name, "exists": False, "document_count": 0}

            stats_response = self.client.indices.stats(index=self.index_name)
            index_stats  = stats_response["indices"][self.index_name]["total"]


            return {
                "index_name": self.index_name,
                "exists": True,
                "document_count": index_stats["docs"]["count"],
                "deleted_count": index_stats["docs"]["deleted"],
                "size_in_bytes": index_stats["store"]["size_in_bytes"],
            }

        except Exception as e:
            logger.error(f"Error getting index stats: {e}")
            return {"index_name": self.index_name, "exists": False, "document_count": 0, "error": str(e)}



    def setup_indices(self, force: bool = False) -> bool:
        """Create the chunks index and the RRF pipeline.

        :param force: Delete the chunks index first. All chunks must then be indexed again.
        :returns: True if the index was created, False if it already existed
        """
        self._create_rrf_pipeline()
        return self._create_hybrid_index(force)

    def _create_hybrid_index(self,force: bool = False) -> bool:
        """Create hybrid index for all search types (BM25, vector, hybrid).

        :param force: If True, recreate index even if it exists
        :returns: True if created, False if already exists
        """

        try:
            if force and self.client.indices.exists(index=self.index_name):
                self.client.indices.delete(index=self.index_name)
                logger.info(f"Deleted existing hybrid index: {self.index_name}")

            if not self.client.indices.exists(index=self.index_name):
                self.client.indices.create(index=self.index_name, body=ARXIV_PAPERS_CHUNKS_MAPPING)
                logger.info(f"Created hybrid index: {self.index_name}")
                return True

            logger.info(f"Hybrid index already exists: {self.index_name}")

            return False

        except Exception as e:
            # Handle race condition when multiple workers start simultaneously:
            # all check exists() -> False, all try to create, only one succeeds.

            if "resource_already_exists_exception" in str(e):
                logger.info(f"Hybrid index already exists (created by another worker): {self.index_name}")
                return False
            logger.error(f"Error creating hybrid index: {e}")
            raise


    def _create_rrf_pipeline(self) -> None:
        """Create or update the search pipeline that merges keyword and vector results."""
        pipeline = {key: value for key, value in HYBRID_RRF_PIPELINE.items() if key != "id"}
        self.client.transport.perform_request("PUT", f"/_search/pipeline/{HYBRID_RRF_PIPELINE['id']}", body=pipeline)

    def create_papers_index(self) -> bool:
        """Create the index for whole papers.

        :returns: True if created, False if it already exists
        """
        if self.client.indices.exists(index=self.papers_index):
            return False

        try:
            self.client.indices.create(index=self.papers_index, body=ARXIV_PAPERS_MAPPING)
        except RequestError as e:
            # The API and Airflow can both try to create it at the same moment
            if e.error == "resource_already_exists_exception":
                return False
            raise

        logger.info(f"Created papers index: {self.papers_index}")
        return True

    def index_papers(self, papers: List[Paper]) -> Dict[str, Any]:
        """Add papers to the papers index, replacing any that are already there.

        :param papers: Papers loaded from PostgreSQL
        :returns: Number of papers indexed, and one error message per rejected paper
        :raises opensearchpy.OpenSearchException: If OpenSearch cannot be reached
        """
        actions = [
            # Using arxiv_id as the document ID means indexing a paper twice updates it
            {"_index": self.papers_index, "_id": paper.arxiv_id, "_source": self._paper_to_document(paper)}
            for paper in papers
        ]
        indexed, failures = helpers.bulk(self.client, actions, refresh=True, raise_on_error=False, request_timeout=60)

        errors = [f"{failure['index']['_id']}: {failure['index']['error']}" for failure in failures]
        for error in errors:
            logger.error(f"Paper not indexed: {error}")

        logger.info(f"Indexed {indexed} papers, {len(errors)} failed")
        return {"indexed": indexed, "errors": errors}

    @staticmethod
    def _paper_to_document(paper: Paper) -> Dict[str, Any]:
        """Convert a database row to the fields listed in ARXIV_PAPERS_MAPPING."""
        return {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "authors": ", ".join(paper.authors),
            "abstract": paper.abstract,
            "raw_text": paper.raw_text,
            "categories": paper.categories,
            "pdf_url": paper.pdf_url,
            "published_date": paper.published_date,
            "created_at": paper.created_at,
            "updated_at": paper.updated_at,
        }

    def search_papers(
        self, query: str, size: int = 10, from_: int = 0, categories: Optional[List[str]] = None, latest: bool = False
    ) -> Dict[str, Any]:
        """BM25 search over whole papers.

        :param query: Search text
        :param size: Number of results to return
        :param from_: Number of results to skip
        :param categories: Only return papers in at least one of these categories
        :param latest: Sort by date instead of relevance
        :returns: Total number of matches, and the papers on this page
        :raises opensearchpy.OpenSearchException: If the search fails, so callers can tell it apart from "no results"
        """
        search_body = QueryBuilder(
            query=query, size=size, from_=from_, categories=categories, latest_papers=latest
        ).build()
        response = self.client.search(index=self.papers_index, body=search_body)

        hits = []
        for hit in response["hits"]["hits"]:
            hits.append({**hit["_source"], "score": hit["_score"], "highlights": hit.get("highlight")})

        total = response["hits"]["total"]["value"]
        logger.info(f"Paper search for '{query[:50]}' returned {total} results")
        return {"total": total, "hits": hits}

    def search_unified(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        size: int = 10,
        from_: int = 0,
        categories: Optional[List[str]] = None,
        latest: bool = False,
        use_hybrid: bool = True,
        min_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Search chunks: hybrid when there is an embedding, otherwise BM25.

        :param query: Search text
        :param query_embedding: Embedding of the search text
        :param size: Number of results to return
        :param from_: Number of results to skip
        :param categories: Only return chunks of papers in at least one of these categories
        :param latest: Sort by date instead of relevance (BM25 only)
        :param use_hybrid: Set to False to use BM25 even when there is an embedding
        :param min_score: Leave out results that score lower
        :returns: Total number of matches, and the chunks on this page
        :raises opensearchpy.OpenSearchException: If the search fails, so callers can tell it apart from "no results"
        """
        bm25_body = QueryBuilder(
            query=query, size=size, from_=from_, categories=categories, latest_papers=latest, search_chunks=True
        ).build()

        if not query_embedding or not use_hybrid:
            if min_score:
                bm25_body["min_score"] = min_score
            return self._search_chunks(bm25_body)

        # Each search contributes this many results to the merge. Kept the same for the first pages,
        # because a different number can change the order and repeat results between pages.
        candidates = max(HYBRID_CANDIDATES, from_ + size)
        hybrid_body = {
            "size": size,
            "from": from_,
            "query": {
                "hybrid": {
                    "pagination_depth": candidates,
                    "queries": [bm25_body["query"], self._vector_query(query_embedding, candidates, categories)],
                }
            },
            "_source": bm25_body["_source"],
            "highlight": bm25_body["highlight"],
        }
        pipeline = HYBRID_RRF_PIPELINE["id"]
        try:
            results = self._search_chunks(hybrid_body, search_pipeline=pipeline)
        except RequestError as e:
            # Unlike a normal search, a hybrid search fails when "from" is past the last result
            if "Reached end of search result" not in str(e.info):
                raise
            first_page = self._search_chunks({**hybrid_body, "from": 0}, search_pipeline=pipeline)
            return {"total": first_page["total"], "hits": []}

        results["hits"] = [hit for hit in results["hits"] if hit["score"] >= min_score]
        return results

    def search_chunks_vector(
        self, query_embedding: List[float], size: int = 10, categories: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Search chunks by meaning only."""
        return self._search_chunks(
            {
                "size": size,
                "query": self._vector_query(query_embedding, size, categories),
                "_source": {"excludes": ["embedding"]},
            }
        )

    @staticmethod
    def _vector_query(embedding: List[float], k: int, categories: Optional[List[str]]) -> Dict[str, Any]:
        """Find the k chunks whose embeddings are closest to the given one."""
        knn: Dict[str, Any] = {"vector": embedding, "k": k}
        if categories:
            # Inside "knn", so that the k nearest are chosen among matching chunks only
            knn["filter"] = {"terms": {"categories": categories}}
        return {"knn": {"embedding": knn}}

    def _search_chunks(self, body: Dict[str, Any], **params: Any) -> Dict[str, Any]:
        response = self.client.search(index=self.index_name, body=body, params=params)

        hits = []
        for hit in response["hits"]["hits"]:
            hits.append(
                {**hit["_source"], "chunk_id": hit["_id"], "score": hit["_score"], "highlights": hit.get("highlight")}
            )
        return {"total": response["hits"]["total"]["value"], "hits": hits}

    def replace_paper_chunks(self, arxiv_id: str, documents: List[Dict[str, Any]]) -> None:
        """Delete a paper's old chunks and store the new ones.

        :param arxiv_id: Paper the chunks belong to
        :param documents: Chunks with the fields listed in ARXIV_PAPERS_CHUNKS_MAPPING
        :raises opensearchpy.OpenSearchException: If any chunk could not be stored
        """
        self.delete_paper_chunks(arxiv_id)
        actions = [{"_index": self.index_name, "_id": doc["chunk_id"], "_source": doc} for doc in documents]
        try:
            helpers.bulk(self.client, actions, refresh=True, request_timeout=60)
        except OpenSearchException:
            # A half-stored paper would look finished, and the next run would skip it
            self.delete_paper_chunks(arxiv_id)
            raise

    def delete_paper_chunks(self, arxiv_id: str) -> int:
        """Delete all chunks of a paper.

        :returns: Number of chunks deleted
        """
        response = self.client.delete_by_query(
            index=self.index_name, body={"query": {"term": {"arxiv_id": arxiv_id}}}, refresh=True
        )
        return response["deleted"]

    def get_chunks_version(self, arxiv_id: str) -> Optional[str]:
        """Get the updated_at of the paper when its chunks were stored, or None if it has no chunks."""
        body = {"size": 1, "query": {"term": {"arxiv_id": arxiv_id}}, "_source": ["updated_at"]}
        hits = self.client.search(index=self.index_name, body=body)["hits"]["hits"]
        return hits[0]["_source"]["updated_at"] if hits else None

    def get_chunks_by_paper(self, arxiv_id: str) -> List[Dict[str, Any]]:
        """Get all chunks of a paper in reading order, without their embeddings."""
        body = {
            "size": 1000,
            "query": {"term": {"arxiv_id": arxiv_id}},
            "sort": [{"chunk_index": "asc"}],
            "_source": {"excludes": ["embedding"]},
        }
        return [hit["_source"] for hit in self.client.search(index=self.index_name, body=body)["hits"]["hits"]]
