from src.config import get_settings


def test_opensearch_host_from_env(monkeypatch):
    monkeypatch.setenv("POSTGRES_DATABASE_URL", "postgresql://u:p@localhost:5432/db")
    monkeypatch.setenv("OPENSEARCH__HOST", "http://opensearch:9200")
    get_settings.cache_clear()
    assert get_settings().opensearch.host == "http://opensearch:9200"
    get_settings.cache_clear()
