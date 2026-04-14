from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session


async def _login(client, db):
    user_id = await db.create_user(
        username="admin", password_hash=hash_password("hunter22!")
    )
    token = sign_session(
        secret=client._transport.app.state.session_secret,
        user_id=user_id,
    )
    client.cookies.set(SESSION_COOKIE_NAME, token)
    return user_id


async def test_admin_requires_session(client, db):
    await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    resp = await client.get("/admin", follow_redirects=False)
    assert resp.status_code == 401


async def test_admin_dashboard_renders(client, db):
    await _login(client, db)
    resp = await client.get("/admin")
    assert resp.status_code == 200
    assert "Dashboard" in resp.text
    assert "Last inference" in resp.text
