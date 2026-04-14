from freezegun import freeze_time

from app.auth import CSRF_MAX_AGE_SECONDS, issue_csrf_token, verify_csrf_token


def test_csrf_round_trip():
    token = issue_csrf_token(secret="x" * 40, user_id=7)
    assert verify_csrf_token(secret="x" * 40, user_id=7, token=token) is True


def test_csrf_rejects_wrong_user_id():
    token = issue_csrf_token(secret="x" * 40, user_id=7)
    assert verify_csrf_token(secret="x" * 40, user_id=8, token=token) is False


def test_csrf_rejects_wrong_secret():
    token = issue_csrf_token(secret="x" * 40, user_id=7)
    assert verify_csrf_token(secret="y" * 40, user_id=7, token=token) is False


def test_csrf_expires():
    with freeze_time("2026-04-14 12:00:00"):
        token = issue_csrf_token(secret="x" * 40, user_id=7)
    with freeze_time("2026-04-14 12:00:00") as f:
        f.tick(delta=CSRF_MAX_AGE_SECONDS + 1)
        assert verify_csrf_token(secret="x" * 40, user_id=7, token=token) is False
