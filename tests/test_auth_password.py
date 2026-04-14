from app.auth import hash_password, verify_password


def test_hash_is_not_plaintext():
    h = hash_password("hunter2")
    assert h != "hunter2"
    assert h.startswith("$argon2id$")


def test_verify_correct_password():
    h = hash_password("hunter2")
    assert verify_password(h, "hunter2") is True


def test_verify_wrong_password():
    h = hash_password("hunter2")
    assert verify_password(h, "wrong") is False


def test_verify_rejects_malformed_hash():
    assert verify_password("not-a-hash", "anything") is False
