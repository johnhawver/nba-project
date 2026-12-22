"""Kalshi REST client: Ed25519/RSA request signing + helpers."""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API_BASE = "https://external-api.kalshi.com/trade-api/v2"
DEFAULT_WS_URL = "wss://external-api-ws.kalshi.com/trade-api/ws/v2"
WS_SIGN_PATH = "/trade-api/ws/v2"


def load_env() -> None:
    load_dotenv(REPO_ROOT / ".env")


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def load_private_key(key_path: Path):
    with open(key_path, "rb") as f:
        return serialization.load_pem_private_key(
            f.read(), password=None, backend=default_backend()
        )


def create_signature(private_key, timestamp: str, method: str, path: str) -> str:
    path_without_query = path.split("?", 1)[0]
    message = f"{timestamp}{method.upper()}{path_without_query}".encode("utf-8")
    if isinstance(private_key, Ed25519PrivateKey):
        signature = private_key.sign(message)
    else:
        signature = private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
    return base64.b64encode(signature).decode("utf-8")


class KalshiClient:
    def __init__(
        self,
        api_key_id: str | None = None,
        private_key_path: str | Path | None = None,
        api_base: str | None = None,
    ) -> None:
        load_env()
        self.api_key_id = api_key_id or os.getenv("KALSHI_API_KEY_ID")
        key_path = private_key_path or os.getenv("KALSHI_PRIVATE_KEY_PATH")
        self.api_base = (api_base or os.getenv("KALSHI_API_BASE") or DEFAULT_API_BASE).rstrip(
            "/"
        )
        self.ws_url = os.getenv("KALSHI_WS_BASE") or DEFAULT_WS_URL
        if not self.api_key_id or not key_path:
            raise ValueError("KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH are required")
        self.private_key = load_private_key(resolve_path(str(key_path)))
        self.session = requests.Session()

    def _headers(self, method: str, full_path: str) -> dict[str, str]:
        timestamp = str(int(time.time() * 1000))
        signature = create_signature(self.private_key, timestamp, method, full_path)
        return {
            "KALSHI-ACCESS-KEY": self.api_key_id,
            "KALSHI-ACCESS-SIGNATURE": signature,
            "KALSHI-ACCESS-TIMESTAMP": timestamp,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def ws_headers(self) -> dict[str, str]:
        """Auth headers for the WebSocket handshake (sign GET /trade-api/ws/v2)."""
        return self._headers("GET", WS_SIGN_PATH)

    def request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        if not endpoint.startswith("/"):
            endpoint = "/" + endpoint
        url = f"{self.api_base}{endpoint}"
        sign_path = urlparse(url).path
        headers = self._headers(method.upper(), sign_path)
        resp = self.session.request(
            method.upper(), url, headers=headers, params=params, timeout=timeout
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Kalshi {method.upper()} {endpoint} -> {resp.status_code}: {resp.text[:500]}"
            )
        if not resp.content:
            return {}
        return resp.json()

    def get(self, endpoint: str, **params: Any) -> dict[str, Any]:
        clean = {k: v for k, v in params.items() if v is not None}
        return self.request("GET", endpoint, params=clean or None)

    def get_balance(self) -> dict[str, Any]:
        return self.get("/portfolio/balance")

    def iter_markets(self, **params: Any):
        cursor = None
        while True:
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            data = self.get("/markets", **page_params)
            markets = data.get("markets") or []
            for m in markets:
                yield m
            cursor = data.get("cursor") or None
            if not cursor or not markets:
                break

    def get_orderbook(self, ticker: str, depth: int = 10) -> dict[str, Any]:
        return self.get(f"/markets/{ticker}/orderbook", depth=depth)
