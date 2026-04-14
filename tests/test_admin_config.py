import re

from app.auth import SESSION_COOKIE_NAME, hash_password, sign_session


async def _login(client, db):
    uid = await db.create_user(
        username="admin", password_hash=hash_password("x" * 10)
    )
    client.cookies.set(
        SESSION_COOKIE_NAME,
        sign_session(
            secret=client._transport.app.state.session_secret, user_id=uid
        ),
    )


async def _csrf(client):
    text = (await client.get("/admin/config")).text
    return re.search(
        r'name="csrf_token"[^>]*value="([^"]+)"', text
    ).group(1)


async def test_config_page_renders(client, db):
    await _login(client, db)
    resp = await client.get("/admin/config")
    assert resp.status_code == 200
    assert "shutdown_after_minutes" in resp.text


async def test_config_save_writes_db(client, db):
    await _login(client, db)
    csrf = await _csrf(client)
    resp = await client.post(
        "/admin/config",
        data={
            "csrf_token": csrf,
            "shutdown_after_minutes": "5",
            "runpod_pod_id": "pod-xyz",
            "runpod_api_key": "rk-secret",
        },
        follow_redirects=False,
    )
    assert resp.status_code in (302, 303, 307)
    assert await db.get_config_value("shutdown_after_minutes") == "5"
    assert await db.get_config_value("runpod_pod_id") == "pod-xyz"
    assert await db.get_config_value("runpod_api_key") == "rk-secret"


async def test_config_empty_does_not_clear_existing(client, db):
    await _login(client, db)
    await db.set_config_value("runpod_pod_id", "old")
    csrf = await _csrf(client)
    await client.post(
        "/admin/config",
        data={
            "csrf_token": csrf,
            "shutdown_after_minutes": "15",
            "runpod_pod_id": "",
            "runpod_api_key": "",
        },
    )
    assert await db.get_config_value("runpod_pod_id") == "old"


async def test_config_explicit_clear_removes_value(client, db):
    await _login(client, db)
    await db.set_config_value("runpod_pod_id", "old")
    await db.set_config_value("runpod_api_key", "rk-old")
    csrf = await _csrf(client)
    await client.post(
        "/admin/config",
        data={
            "csrf_token": csrf,
            "shutdown_after_minutes": "15",
            "runpod_pod_id": "",
            "runpod_api_key": "",
            "clear_runpod_pod_id": "1",
            "clear_runpod_api_key": "1",
        },
    )
    assert await db.get_config_value("runpod_pod_id") is None
    assert await db.get_config_value("runpod_api_key") is None


async def test_config_form_does_not_render_api_key_value(client, db):
    await _login(client, db)
    await db.set_config_value("runpod_api_key", "super-secret-token-xyz")
    resp = await client.get("/admin/config")
    assert "super-secret-token-xyz" not in resp.text
