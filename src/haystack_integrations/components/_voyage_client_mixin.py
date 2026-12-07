import os
from importlib import metadata

from haystack.utils.auth import Secret
from voyageai import AsyncClient, Client

PACKAGE_NAME = "voyage-embedders-haystack"


def _package_version() -> str:
    """Version of the installed package, or "unknown" if it is not installed (for example in a source checkout)."""
    try:
        return metadata.version(PACKAGE_NAME)
    except metadata.PackageNotFoundError:
        return "unknown"


class VoyageClientMixin:
    """Shared lifecycle management for Voyage AI by MongoDB sync and async clients.

    Provides lazy initialization via ``client`` / ``async_client`` properties
    that auto-heal by calling ``warm_up()`` when the backing field is ``None``.
    Subclasses must call ``_init_client_lifecycle`` in their ``__init__``.
    """

    _client: Client | None
    _async_client: AsyncClient | None
    _timeout: int
    _max_retries: int

    def _init_client_lifecycle(
        self,
        api_key: Secret,
        timeout: int | None,
        max_retries: int | None,
        default_timeout: int = 30,
        default_max_retries: int = 5,
    ) -> None:
        self.api_key = api_key
        if timeout is None:
            timeout = int(os.environ.get("VOYAGE_TIMEOUT", str(default_timeout)))
        if max_retries is None:
            max_retries = int(os.environ.get("VOYAGE_MAX_RETRIES", str(default_max_retries)))
        self._timeout = timeout
        self._max_retries = max_retries
        self._client = None
        self._async_client = None

    @property
    def client(self) -> Client:
        """Get the synchronous Voyage AI by MongoDB client, initializing it on first access."""
        if self._client is None:
            self.warm_up()
        return self._client  # ty: ignore

    @property
    def async_client(self) -> AsyncClient:
        """Get the asynchronous Voyage AI by MongoDB client, initializing it on first access."""
        if self._async_client is None:
            self.warm_up()
        return self._async_client  # ty: ignore

    def warm_up(self) -> None:
        """Initialize the Voyage AI by MongoDB clients if they haven't been initialized yet."""
        if self._client is not None and self._async_client is not None:
            return
        api_key = self.api_key.resolve_value()
        if self._client is None:
            self._client = Client(api_key=api_key, max_retries=self._max_retries, timeout=self._timeout)
            # Identify this integration to the API in the `X-Voyage-Wrapper` header.
            self._client.append_client_metadata(PACKAGE_NAME, _package_version())
        if self._async_client is None:
            self._async_client = AsyncClient(api_key=api_key, max_retries=self._max_retries, timeout=self._timeout)
            self._async_client.append_client_metadata(PACKAGE_NAME, _package_version())
