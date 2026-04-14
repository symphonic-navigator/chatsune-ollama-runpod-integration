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
