"""Tests for rag_serve.py's HTTP contract -- spins up a real
ThreadingHTTPServer on a random local port with a fake embed client and a
temp vector store, per ADR-003's testing requirements."""

import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from unittest.mock import Mock

import pytest
import requests

from newshelper.rag_embed import FakeEmbedClient
from newshelper.rag_serve import make_handler
from newshelper.rag_store import Chunk, VectorStore
from tests.helpers import make_config


@contextmanager
def _serving(store, embed_client):
    """Run the service on a free local port and yield its base URL."""
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(store, embed_client, make_config())
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.fixture(name="running_server")
def _running_server(tmp_path):
    store = VectorStore(tmp_path / "store")
    store.add(
        "current",
        [
            Chunk(
                chunk_id="c1", doc_id="d1", text="City council approves transit funding",
                title="Transit story", url="https://example.com/transit", build_id="b1",
                published_at="2026-07-20", vector=[1.0, 0.0, 0.0, 0.0],
            )
        ],
    )
    with _serving(store, FakeEmbedClient(dimension=4)) as url:
        yield url


def _ask(base_url, query):
    return requests.post(f"{base_url}/retrieve", json={"query": query}, timeout=5)


def test_get_root_returns_ok_status(running_server):
    response = requests.get(f"{running_server}/", timeout=5)
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_unknown_path_is_404(running_server):
    response = requests.get(f"{running_server}/nope", timeout=5)
    assert response.status_code == 404


def test_post_retrieve_returns_results(running_server):
    response = _ask(running_server, "transit funding")
    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 1
    assert body["results"][0]["title"] == "Transit story"
    assert body["results"][0]["url"] == "https://example.com/transit"
    assert isinstance(body["results"][0]["distance"], float)


def test_post_retrieve_empty_query_returns_empty_results(running_server):
    response = _ask(running_server, "")
    assert response.status_code == 200
    assert response.json() == {"overview": False, "results": []}


def test_post_retrieve_missing_query_key_returns_empty_results(running_server):
    response = requests.post(f"{running_server}/retrieve", json={}, timeout=5)
    assert response.status_code == 200
    assert response.json() == {"overview": False, "results": []}


def test_post_retrieve_non_string_query_is_bad_request(running_server):
    response = _ask(running_server, 123)
    assert response.status_code == 400


def test_post_retrieve_invalid_json_is_bad_request(running_server):
    response = requests.post(
        f"{running_server}/retrieve",
        data="not json",
        headers={"Content-Type": "application/json"},
        timeout=5,
    )
    assert response.status_code == 400


def test_post_unknown_path_is_404(running_server):
    response = requests.post(f"{running_server}/nope", json={"query": "x"}, timeout=5)
    assert response.status_code == 404


def test_post_retrieve_surfaces_embedding_failure_as_502(tmp_path):
    failing = Mock()
    failing.embed.side_effect = RuntimeError("upstream embedding model unavailable")
    with _serving(VectorStore(tmp_path / "store"), failing) as url:
        assert _ask(url, "x").status_code == 502


def test_general_question_returns_the_newest_digest_as_an_overview(running_server):
    body = _ask(running_server, "latest news").json()
    assert body["overview"] is True
    assert [(r["title"], r["distance"]) for r in body["results"]] == [("Transit story", None)]


def test_specific_question_is_not_an_overview(running_server):
    body = _ask(running_server, "transit funding").json()
    assert body["overview"] is False
