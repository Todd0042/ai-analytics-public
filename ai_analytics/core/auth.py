"""Salted scrypt authentication, HMAC-signed session cookies, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque
from typing import Iterable


SESSION_COOKIE_NAME = "ai_analytics_session"
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Create a salted scrypt digest string: scrypt$<salt_hex>$<dk_hex>."""
    salt_bytes = salt if salt is not None else secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=32,
    )
    return f"scrypt${salt_bytes.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a salted scrypt digest."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt_bytes = bytes.fromhex(parts[1])
        expected_dk = bytes.fromhex(parts[2])
    except ValueError:
        return False
    actual_dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=len(expected_dk),
    )
    return hmac.compare_digest(actual_dk, expected_dk)


def verify_credentials(
    username: str,
    password: str,
    expected_username: str,
    expected_hash: str,
) -> bool:
    """Verify both username and password without short-circuit timing leaks."""
    user_ok = hmac.compare_digest(
        (username or "").encode("utf-8"),
        (expected_username or "").encode("utf-8"),
    )
    pass_ok = verify_password(password, expected_hash)
    return user_ok and pass_ok


def create_session_token(
    username: str,
    secret: str,
    ttl_seconds: int = 14 * 86400,
    now: float | None = None,
) -> str:
    expires = int((now if now is not None else time.time()) + ttl_seconds)
    payload = f"{username}.{expires}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_session_token(
    token: str | None,
    secret: str,
    expected_username: str | None = None,
    now: float | None = None,
) -> str | None:
    """Return authenticated username if token signature and expiry are valid."""
    if not token or not secret:
        return None
    parts = token.rsplit(".", 2)
    if len(parts) != 3:
        return None
    username, expires_str, sig_hex = parts
    try:
        expires = int(expires_str)
    except ValueError:
        return None
    current = now if now is not None else time.time()
    if expires <= int(current):
        return None
    payload = f"{username}.{expires}"
    expected_sig = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig_hex, expected_sig):
        return None
    if expected_username is not None and not hmac.compare_digest(username, expected_username):
        return None
    return username


def safe_next_path(next_path: str | None) -> str:
    """Allow only local relative redirects to prevent open-redirect bugs."""
    if not next_path:
        return "/"
    cleaned = next_path.strip()
    if not cleaned.startswith("/") or cleaned.startswith("//") or "\\" in cleaned:
        return "/"
    return cleaned


class LoginRateLimiter:
    """Simple per-IP sliding window limiter for failed logins."""

    def __init__(self, max_failures: int = 10, window_seconds: int = 900) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> deque[float]:
        bucket = self._failures[key]
        cutoff = now - self.window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        return bucket

    def is_blocked(self, key: str, now: float | None = None) -> bool:
        ts = now if now is not None else time.time()
        bucket = self._prune(key, ts)
        return len(bucket) >= self.max_failures

    def record_failure(self, key: str, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        bucket = self._prune(key, ts)
        bucket.append(ts)

    def reset(self, key: str) -> None:
        self._failures.pop(key, None)


def is_public_path(path: str, extra_prefixes: Iterable[str] = ()) -> bool:
    """Only strictly public health/robots/login endpoints bypass the auth gate."""
    if path in {"/login", "/logout", "/robots.txt", "/api/health"}:
        return True
    if path in {"/static/css/app.css", "/static/js/theme.js"}:
        return True
    return any(path.startswith(prefix) for prefix in extra_prefixes)
