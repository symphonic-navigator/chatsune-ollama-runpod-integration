async def test_schema_creates_expected_tables(db):
    cursor = await db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
    )
    rows = await cursor.fetchall()
    names = [row[0] for row in rows]
    assert names == ["api_keys", "config", "users"]


async def test_schema_is_idempotent(tmp_path):
    from app.database import Database
    path = str(tmp_path / "idem.db")
    for _ in range(2):
        db = Database(path)
        await db.connect()
        await db.close()
    db = Database(path)
    await db.connect()
    cursor = await db.conn.execute("SELECT COUNT(*) FROM users")
    (count,) = await cursor.fetchone()
    assert count == 0
    await db.close()


async def test_connect_creates_parent_directory(tmp_path):
    from app.database import Database
    nested = tmp_path / "deep" / "nested" / "core.db"
    db = Database(str(nested))
    await db.connect()
    assert nested.exists()
    await db.close()


async def test_create_and_fetch_user(db):
    user_id = await db.create_user(
        username="admin", password_hash="argon2$...stub..."
    )
    assert user_id == 1

    row = await db.get_user_by_username("admin")
    assert row is not None
    assert row["username"] == "admin"
    assert row["password_hash"] == "argon2$...stub..."
    assert row["is_admin"] == 1
    assert row["created_at"]


async def test_has_any_user(db):
    assert await db.has_any_user() is False
    await db.create_user(username="admin", password_hash="x")
    assert await db.has_any_user() is True


async def test_api_key_crud(db):
    key_id = await db.create_api_key(
        name="Chatsune prod", key_hash="abc123", key_prefix="cori_ab"
    )
    assert key_id == 1

    rows = await db.list_api_keys()
    assert len(rows) == 1
    assert rows[0]["name"] == "Chatsune prod"
    assert rows[0]["key_prefix"] == "cori_ab"
    assert rows[0]["last_used_at"] is None

    row = await db.get_api_key_by_hash("abc123")
    assert row is not None
    assert row["id"] == key_id

    await db.touch_api_key_last_used(key_id)
    row = await db.get_api_key_by_hash("abc123")
    assert row["last_used_at"] is not None

    await db.delete_api_key(key_id)
    assert await db.list_api_keys() == []


async def test_config_set_get_and_delete(db):
    assert await db.get_config_value("shutdown_after_minutes") is None
    await db.set_config_value("shutdown_after_minutes", "15")
    assert await db.get_config_value("shutdown_after_minutes") == "15"
    await db.set_config_value("shutdown_after_minutes", "30")
    assert await db.get_config_value("shutdown_after_minutes") == "30"
    await db.delete_config_value("shutdown_after_minutes")
    assert await db.get_config_value("shutdown_after_minutes") is None


async def test_config_many(db):
    await db.set_config_value("a", "1")
    await db.set_config_value("b", "2")
    all_values = await db.get_all_config()
    assert all_values == {"a": "1", "b": "2"}
