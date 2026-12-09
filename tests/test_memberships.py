from app.models import Membership
from tests.tenancy_helpers import auth, mint_token


async def test_register_creates_owner_membership_and_lists_orgs(make_client):
    anon = await make_client()
    reg = await anon.post(
        "/auth/register",
        json={"tenant_name": "Alpha Org", "email": "alice@alpha.test", "password": "password-123"},
    )
    assert reg.status_code == 201
    tok = reg.json()["access_token"]

    orgs = await anon.get("/auth/orgs", headers=auth(tok))
    assert orgs.status_code == 200
    assert orgs.json() == [
        {
            "tenant_id": reg.json()["tenant_id"],
            "tenant_name": "Alpha Org",
            "tenant_slug": "alpha-org",
            "role": "owner",
            "is_current": True,
        }
    ]


async def test_user_can_switch_orgs_and_role_comes_from_selected_membership(client, make_client, session):
    # `client` is owner of Tenant 1 ("Default Co"). Create Tenant 2 ("Beta Org").
    me_a = (await client.get("/me")).json()
    owner_b = await make_client(
        register={"tenant_name": "Beta Org", "email": "boss@beta.test", "password": "password-123"}
    )
    me_b = (await owner_b.get("/me")).json()

    # Grant Tenant 1's owner a `viewer` membership in Tenant 2.
    session.add(Membership(user_id=me_a["id"], tenant_id=me_b["tenant_id"], role="viewer"))
    await session.commit()

    # Tenant 1's user can list both orgs; Tenant 2's owner still only sees Beta Org.
    orgs_a = (await client.get("/auth/orgs")).json()
    assert [o["tenant_name"] for o in orgs_a] == ["Default Co", "Beta Org"]
    assert [o["is_current"] for o in orgs_a] == [True, False]
    assert [o["tenant_name"] for o in (await owner_b.get("/auth/orgs")).json()] == ["Beta Org"]

    # Upload a doc in Default Co (as owner) and a doc in Beta Org (as boss@beta.test).
    doc_a = (
        await client.post("/documents", files={"file": ("a.txt", b"Alpha secret content.")})
    ).json()["id"]
    doc_b = (
        await owner_b.post("/documents", files={"file": ("b.txt", b"Beta shared content.")})
    ).json()["id"]

    # Switch Tenant 1's user into Beta Org -> token now has tenant_id=Beta, role=viewer.
    sw = await client.post("/auth/select-org", json={"tenant_id": me_b["tenant_id"]})
    assert sw.status_code == 200
    beta_tok = sw.json()["access_token"]
    assert sw.json()["tenant_id"] == me_b["tenant_id"]
    assert sw.json()["role"] == "viewer"

    me_switched = (await client.get("/me", headers=auth(beta_tok))).json()
    assert me_switched["tenant_id"] == me_b["tenant_id"]
    assert me_switched["role"] == "viewer"

    # In Beta Org, user can read Beta's doc, cannot see Alpha's doc (404), and cannot upload (403 viewer).
    assert (await client.get(f"/documents/{doc_b}", headers=auth(beta_tok))).status_code == 200
    assert (await client.get(f"/documents/{doc_a}", headers=auth(beta_tok))).status_code == 404
    up = await client.post(
        "/documents",
        files={"file": ("x.txt", b"should fail")},
        headers=auth(beta_tok),
    )
    assert up.status_code == 403

    # Beta's owner promotes that member from viewer -> editor: takes effect immediately on beta_tok.
    patch = await owner_b.patch(f"/users/{me_a['id']}", json={"role": "editor"})
    assert patch.status_code == 200 and patch.json()["role"] == "editor"
    up_ok = await client.post(
        "/documents",
        files={"file": ("x.txt", b"now allowed")},
        headers=auth(beta_tok),
    )
    assert up_ok.status_code == 202


async def test_cannot_switch_to_or_forge_token_for_non_member_org(client, make_client):
    other = await make_client(
        register={"tenant_name": "Gamma Org", "email": "owner@gamma.test", "password": "password-123"}
    )
    gamma_tid = (await other.get("/me")).json()["tenant_id"]
    me = (await client.get("/me")).json()

    # Selecting an org without membership is rejected (403).
    denied = await client.post("/auth/select-org", json={"tenant_id": gamma_tid})
    assert denied.status_code == 403

    # Even a signed token claiming gamma_tid is rejected (401) by get_principal.
    forged = mint_token(me["id"], gamma_tid)
    assert (await client.get("/me", headers=auth(forged))).status_code == 401


async def test_dashboard_includes_org_selector(client):
    resp = await client.get("/dashboard")
    assert resp.status_code == 200
    assert 'id="orgSelect"' in resp.text
    assert "/auth/orgs" in resp.text
    assert "/auth/select-org" in resp.text
