"""OpenSearch index definition for whole papers (keyword search).

One document is one paper. Chunks with embeddings are defined in index_config_hybrid.py.
"""

ARXIV_PAPERS_MAPPING = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,  # a replica needs a second OpenSearch node
        "analysis": {
            "analyzer": {
                # "The Neural Networks" -> "neural", "network"
                "text_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "stop", "snowball"],
                },
            }
        },
    },
    "mappings": {
        "dynamic": "strict",  # reject documents that contain a field not listed here
        "properties": {
            "arxiv_id": {"type": "keyword"},
            "title": {"type": "text", "analyzer": "text_analyzer"},
            # No stemming or stop words for names: "An" and "Will" are real author names
            "authors": {"type": "text", "analyzer": "standard"},
            "abstract": {"type": "text", "analyzer": "text_analyzer"},
            "raw_text": {"type": "text", "analyzer": "text_analyzer"},
            "categories": {"type": "keyword"},
            "pdf_url": {"type": "keyword"},
            "published_date": {"type": "date"},
            "created_at": {"type": "date"},
            "updated_at": {"type": "date"},
        },
    },
}


