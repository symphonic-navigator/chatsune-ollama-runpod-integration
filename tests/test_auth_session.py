from freezegun import freeze_time

from app.auth import (
    SESSION_MAX_AGE_SECONDS,
    get_or_create_session_secret,
    sign_session,
    verify_session,
)


async def test_session_secret_is_generated_once(db):
    s1 = await get_or_create_session_secret(db)
    s2 = await get_or_create_session_secret(db)
    assert s1 == s2
    assert len(s1) >= 32


def test_session_sign_and_verify_round_trip():
    token = sign_session(secret="x" * 40, user_id=42)
    assert verify_session(secret="x" * 40, token=token) == 42


def test_session_wrong_secret_rejects():
    token = sign_session(secret="x" * 40, user_id=42)
    assert verify_session(secret="y" * 40, token=token) is None


def test_session_tampered_rejects():
    token = sign_session(secret="x" * 40, user_id=42)
    # Truncate the signature — guaranteed invalid, no probabilistic collision.
    assert verify_session(secret="x" * 40, token=token[:-4]) is None
    # Splice in a different payload but keep the original signature.
    payload, _, sig = token.partition(".")
    other_payload = sign_session(secret="x" * 40, user_id=99).split(".", 1)[0]
    assert verify_session(secret="x" * 40, token=f"{other_payload}.{sig}") is None


def test_session_expires():
    with freeze_time("2026-04-14 12:00:00"):
        token = sign_session(secret="x" * 40, user_id=42)
    with freeze_time("2026-04-14 12:00:00") as frozen:
        frozen.tick(delta=SESSION_MAX_AGE_SECONDS + 1)
        assert verify_session(secret="x" * 40, token=token) is None
