"""Starts the real server in a subprocess and exercises it over HTTP with correctly signed
Twilio and Meta requests. Usage: python scripts/smoke_live.py   (uses a temp DB; sends nothing externally)."""
import hashlib, hmac, json, os, subprocess, sys, tempfile, time, urllib.parse, urllib.request, base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tmp = tempfile.mkdtemp()
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
env = {**os.environ, "HH_CREDENTIALS_FILE": "/nonexistent", "DATABASE_URL": f"sqlite:///{tmp}/t.db", "DATA_DIR": tmp,
       "HH_ADMIN_TOKEN": "admintoken-admintoken-12345", "HH_SECRET_KEY": "secretkey-secretkey-1234567890",
       "HH_PUBLIC_BASE_URL": BASE, "TWILIO_AUTH_TOKEN": "twilio-token", "TWILIO_ACCOUNT_SID": "AC1", "TWILIO_FROM_NUMBER": "+17135550100",
       "APPROVER_1_PHONE": "+17135550001", "APPROVER_2_PHONE": "+17135550002", "META_APP_SECRET": "metasecret",
       "META_WEBHOOK_VERIFY_TOKEN": "vt", "ESCALATION_PHONES": "+17135557777"}
proc = subprocess.Popen([sys.executable, "-m", "hh", "serve", "--host", "127.0.0.1", "--port", str(PORT)], cwd=ROOT, env=env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def req(method, path, data=None, headers=None):
    r = urllib.request.Request(BASE + path, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)

try:
    for _ in range(50):
        try:
            if req("GET", "/healthz")[0] == 200:
                break
        except Exception:
            time.sleep(0.2)
    check("healthz", req("GET", "/healthz")[0] == 200)
    check("admin requires token", req("GET", "/admin/preflight")[0] == 401)
    check("admin with token", req("GET", "/admin/preflight", headers={"X-Admin-Token": env["HH_ADMIN_TOKEN"]})[0] == 200)
    # Twilio: unsigned rejected, signed accepted
    form = {"From": "+17135550001", "Body": "STATUS", "MessageSid": "SM1"}
    body = urllib.parse.urlencode(form).encode()
    check("twilio unsigned rejected", req("POST", "/webhooks/twilio/sms", body, {"Content-Type": "application/x-www-form-urlencoded"})[0] == 403)
    data = BASE + "/webhooks/twilio/sms" + "".join(f"{k}{form[k]}" for k in sorted(form))
    sig = base64.b64encode(hmac.new(b"twilio-token", data.encode(), hashlib.sha1).digest()).decode()
    st, text = req("POST", "/webhooks/twilio/sms", body, {"Content-Type": "application/x-www-form-urlencoded", "X-Twilio-Signature": sig})
    check("twilio signed accepted", st == 200 and "<Response/>" in text)
    # Meta: handshake + signed (unicode) event
    check("meta handshake", req("GET", "/webhooks/meta?hub.mode=subscribe&hub.verify_token=vt&hub.challenge=777") == (200, "777"))
    payload = {"object": "instagram", "entry": [{"id": "1", "changes": [{"field": "comments", "value": {"id": "c1", "text": "Go Hammers \U0001F528", "from": {"id": "9", "username": "fan"}, "media": {"id": "m"}}}]}]}
    raw = json.dumps(payload, ensure_ascii=True).encode()      # Meta-style escaped payload
    sig = "sha256=" + hmac.new(b"metasecret", raw, hashlib.sha256).hexdigest()
    check("meta signed accepted", req("POST", "/webhooks/meta", raw, {"Content-Type": "application/json", "X-Hub-Signature-256": sig})[0] == 200)
    check("meta bad signature rejected", req("POST", "/webhooks/meta", raw, {"Content-Type": "application/json", "X-Hub-Signature-256": "sha256=00"})[0] == 403)
finally:
    proc.terminate()
    proc.wait(timeout=10)
print("ALL PASSED" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
