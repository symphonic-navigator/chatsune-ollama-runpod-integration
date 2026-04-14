import re

from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session


async def _login(client, db):
    user_id = await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    client.cookies.set(
        SESSION_COOKIE_NAME,
        sign_session(
            secret=client._transport.app.state.session_secret,
            user_id=user_id,
        ),
    )
    return user_id


async def _fetch_csrf(client, url="/admin/keys"):
    resp = await client.get(url)
    m = re.search(
        r'name="csrf_token"[^>]*value="([^"]+)"', resp.text
    )
    assert m, "CSRF token field missing"
    return m.group(1)


async def test_keys_page_renders_empty(client, db):
    await _login(client, db)
    resp = await client.get("/admin/keys")
    assert resp.status_code == 200
    assert "No keys yet" in resp.text


async def test_generate_and_list_key(client, db):
    await _login(client, db)
    csrf = await _fetch_csrf(client)
    resp = await client.post(
        "/admin/keys",
        data={"name": "Chatsune prod", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert "cori_" in resp.text
    rows = await db.list_api_keys()
    assert len(rows) == 1 and rows[0]["name"] == "Chatsune prod"


async def test_delete_key(client, db):
    await _login(client, db)
    csrf = await _fetch_csrf(client)
    await client.post(
        "/admin/keys", data={"name": "tmp", "csrf_token": csrf}
    )
    key_id = (await db.list_api_keys())[0]["id"]
    csrf = await _fetch_csrf(client)
    resp = await client.post(
        f"/admin/keys/{key_id}/delete",
        data={"csrf_token": csrf},
        follow_redirects=False,
    )
    assert resp.status_code in (302, 303, 307)
    assert await db.list_api_keys() == []


async def test_generate_rejects_missing_csrf(client, db):
    await _login(client, db)
    resp = await client.post("/admin/keys", data={"name": "x"})
    assert resp.status_code == 400
