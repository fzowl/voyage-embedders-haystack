import json
from importlib import metadata
from unittest.mock import patch

import pytest
import requests
from haystack.utils.auth import Secret

from haystack_integrations.components.embedders.voyage_embedders import VoyageTextEmbedder


def _embedding_response(*_, **__):
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "application/json"
    body = {
        "object": "list",
        "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
        "model": "voyage-4",
        "usage": {"total_tokens": 1},
    }
    response._content = json.dumps(body).encode()
    return response


class TestClientHeaders:
    @pytest.mark.unit
    def test_headers_on_the_wire(self):
        embedder = VoyageTextEmbedder(model="voyage-4", api_key=Secret.from_token("fake-api-key"))

        with patch.object(requests.Session, "request", side_effect=_embedding_response) as request:
            embedder.run("hello")

        headers = request.call_args.kwargs["headers"]
        assert json.loads(request.call_args.kwargs["data"])["model"] == "voyage-4"
        assert headers["X-Voyage-Model"] == "voyage-4"
        assert (
            headers["X-Voyage-Wrapper"] == f"voyage-embedders-haystack/{metadata.version('voyage-embedders-haystack')}"
        )
        assert headers["User-Agent"].startswith("voyageai-python/")

    @pytest.mark.unit
    def test_async_client_is_registered_as_wrapper_too(self):
        embedder = VoyageTextEmbedder(model="voyage-4", api_key=Secret.from_token("fake-api-key"))
        embedder.warm_up()

        expected = f"voyage-embedders-haystack/{metadata.version('voyage-embedders-haystack')}"
        assert embedder.client._metadata_headers["X-Voyage-Wrapper"] == expected
        assert embedder.async_client._metadata_headers["X-Voyage-Wrapper"] == expected

    @pytest.mark.unit
    def test_wrapper_is_registered_once_when_warm_up_is_repeated(self):
        embedder = VoyageTextEmbedder(model="voyage-4", api_key=Secret.from_token("fake-api-key"))
        embedder.warm_up()
        embedder.warm_up()

        assert embedder.client._metadata_headers["X-Voyage-Wrapper"].count("voyage-embedders-haystack/") == 1
