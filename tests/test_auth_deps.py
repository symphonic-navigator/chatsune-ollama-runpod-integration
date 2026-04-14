"""Tests for bearer key and session cookie verification helpers."""
from app.auth import (
    generate_api_key,
    hash_api_key,
    hash_password,
    sign_session,
    verify_bearer_key,
    verify_session_cookie,
)


async def test_verify_bearer_key_happy_path(db):
    key, prefix = generate_api_key()
    key_id = await db.create_api_key(
        name="t", key_hash=hash_api_key(key), key_prefix=prefix
    )
    row = await verify_bearer_key(db=db, authorization=f"Bearer {key}")
    assert row is not None and row["id"] == key_id


async def test_verify_bearer_key_missing_header(db):
    assert await verify_bearer_key(db=db, authorization=None) is None


async def test_verify_bearer_key_wrong_scheme(db):
    assert await verify_bearer_key(db=db, authorization="Basic abc") is None


async def test_verify_bearer_key_unknown_key(db):
    assert await verify_bearer_key(
        db=db, authorization="Bearer cori_unknown"
    ) is None


async def test_verify_bearer_key_updates_last_used(db):
    key, prefix = generate_api_key()
    await db.create_api_key(
        name="t", key_hash=hash_api_key(key), key_prefix=prefix
    )
    row_before = await db.get_api_key_by_hash(hash_api_key(key))
    assert row_before["last_used_at"] is None
    await verify_bearer_key(db=db, authorization=f"Bearer {key}")
    row_after = await db.get_api_key_by_hash(hash_api_key(key))
    assert row_after["last_used_at"] is not None


async def test_verify_session_cookie_happy_path(db):
    user_id = await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    secret = "s" * 40
    token = sign_session(secret=secret, user_id=user_id)
    row = await verify_session_cookie(db=db, secret=secret, cookie=token)
    assert row is not None and row["id"] == user_id


async def test_verify_session_cookie_missing(db):
    assert await verify_session_cookie(
        db=db, secret="s" * 40, cookie=None
    ) is None


async def test_verify_session_cookie_bad_signature(db):
    assert await verify_session_cookie(
        db=db, secret="s" * 40, cookie="garbage"
    ) is None


async def test_verify_session_cookie_user_gone(db):
    token = sign_session(secret="s" * 40, user_id=999)
    assert await verify_session_cookie(
        db=db, secret="s" * 40, cookie=token
    ) is None
