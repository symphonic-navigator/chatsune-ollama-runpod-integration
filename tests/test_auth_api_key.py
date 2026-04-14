from app.auth import API_KEY_PREFIX, generate_api_key, hash_api_key


def test_generate_api_key_shape():
    key, prefix = generate_api_key()
    assert key.startswith(API_KEY_PREFIX)
    assert prefix == key[:8]
    assert len(key) >= 40
    other, _ = generate_api_key()
    assert other != key


def test_hash_api_key_is_deterministic():
    key = "cori_deadbeef" + "x" * 30
    assert hash_api_key(key) == hash_api_key(key)
    assert hash_api_key(key) != hash_api_key(key + "!")
    assert len(hash_api_key(key)) == 64
