"""Authentication primitives: passwords, sessions, API keys, CSRF."""
from __future__ import annotations

import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from itsdangerous import BadSignature, SignatureExpired, TimestampSigner

_hasher = PasswordHasher()


def hash_password(plain: str) -> str:
    return _hasher.hash(plain)


def verify_password(hashed: str, plain: str) -> bool:
    try:
        _hasher.verify(hashed, plain)
        return True
    except (VerifyMismatchError, InvalidHashError, Exception):
        return False


# ---------------------------------------------------------------------------
# Session secret bootstrap
# ---------------------------------------------------------------------------

SESSION_SECRET_KEY = "session_secret"


async def get_or_create_session_secret(db) -> str:
    value = await db.get_config_value(SESSION_SECRET_KEY)
    if value:
        return value
    value = secrets.token_urlsafe(32)
    await db.set_config_value(SESSION_SECRET_KEY, value)
    return value


# ---------------------------------------------------------------------------
# Session signing / verification
# ---------------------------------------------------------------------------

SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 7
SESSION_COOKIE_NAME = "cori_session"


def _signer(secret: str) -> TimestampSigner:
    return TimestampSigner(secret, salt="cori.session")


def sign_session(*, secret: str, user_id: int) -> str:
    return _signer(secret).sign(str(user_id).encode("ascii")).decode("ascii")


def verify_session(*, secret: str, token: str) -> int | None:
    try:
        raw = _signer(secret).unsign(token, max_age=SESSION_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None
    try:
        return int(raw.decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        return None


# ---------------------------------------------------------------------------
# API key generation + hashing
# ---------------------------------------------------------------------------

API_KEY_PREFIX = "cori_"


def generate_api_key() -> tuple[str, str]:
    key = API_KEY_PREFIX + secrets.token_urlsafe(32)
    return key, key[:8]


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# CSRF tokens
# ---------------------------------------------------------------------------

CSRF_MAX_AGE_SECONDS = 60 * 60


def _csrf_signer(secret: str) -> TimestampSigner:
    return TimestampSigner(secret, salt="cori.csrf")


def issue_csrf_token(*, secret: str, user_id: int) -> str:
    return _csrf_signer(secret).sign(str(user_id).encode("ascii")).decode("ascii")


def verify_csrf_token(*, secret: str, user_id: int, token: str) -> bool:
    try:
        raw = _csrf_signer(secret).unsign(token, max_age=CSRF_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return False
    try:
        return int(raw.decode("ascii")) == user_id
    except (ValueError, UnicodeDecodeError):
        return False


# ---------------------------------------------------------------------------
# Route-level verification helpers
# ---------------------------------------------------------------------------


async def verify_bearer_key(*, db, authorization: str | None):
    """Return the api_key row if the Bearer token is valid, else None.

    Side-effect on success: updates last_used_at on the matched key.
    """
    if not authorization:
        return None
    scheme, _, raw = authorization.partition(" ")
    if scheme.lower() != "bearer" or not raw:
        return None
    row = await db.get_api_key_by_hash(hash_api_key(raw.strip()))
    if row is None:
        return None
    await db.touch_api_key_last_used(row["id"])
    return row


async def verify_session_cookie(*, db, secret: str, cookie: str | None):
    """Return the user row if the session cookie is valid, else None."""
    if not cookie:
        return None
    user_id = verify_session(secret=secret, token=cookie)
    if user_id is None:
        return None
    return await db.get_user_by_id(user_id)
