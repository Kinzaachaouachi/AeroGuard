"""Focused adapter tests independent of Objectives 1–5 assets and credentials."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.services.objective6.router import router
from backend.services.objective6.service import OperationsService

TOKEN = "a" * 32


class FixtureHandler(BaseHTTPRequestHandler):
    calls = []
    mode = "ready"

    def send(self, payload, kind="application/json", status=200):
        if isinstance(payload, dict):
            payload = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.calls.append(("GET", self.path))
        if self.path == "/api/data":
            self.send({"kpis": {}, "sim_references": [], "engine_present": True, "groq_ready": False})
        elif self.path == "/app.js":
            self.send(b"function profileChart(){} function scenarioBars(){}" if self.mode == "ready" else b"old", "application/javascript")
        elif self.path == "/pdf/" + TOKEN:
            self.send(b"%PDF-fixture", "application/pdf")
        elif self.path == "/csv/" + TOKEN:
            self.send(b"fixture;value\n", "text/csv; charset=utf-8")
        elif self.path == "/xai.png":
            self.send(b"fixture image bytes", "image/png")
        else:
            self.send({"error": "not found"}, status=404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.calls.append(("POST", self.path, body))
        raw = json.loads(body)
        if raw.get("action") == "history_remove":
            self.send({"error": "Simulation enregistrée introuvable."}, status=400)
        else:
            self.send({"fixture": True, "echo": raw})

    def log_message(self, *args):
        pass


class Objective6Bridge(unittest.TestCase):
    def setUp(self):
        FixtureHandler.calls = []
        FixtureHandler.mode = "ready"
        self.server = HTTPServer(("127.0.0.1", 0), FixtureHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.state.objective6_service = OperationsService(port=self.server.server_port)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_capability_and_safe_static(self):
        r = self.client.get("/api/objective6/status")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ready")
        self.assertTrue(r.json()["engine_detected"])
        self.assertFalse(r.json()["copilot_key_configured"])
        html = self.client.get("/api/objective6/ui/")
        self.assertIn('/api/objective6/ui/app.js', html.text)
        self.assertIn("frame-ancestors 'self'", html.headers["content-security-policy"])
        js = self.client.get("/api/objective6/ui/app.js").text
        for path in ("/action", "/data", "/reports/pdf/", "/reports/csv/", "/assets/xai.png"):
            self.assertIn("/api/objective6" + path, js)
        self.assertNotIn('fetch(\'/api/action\'', js)
        self.assertIn("/api/objective6/ui/style-v9-base.css", self.client.get("/api/objective6/ui/style.css").text)
        self.assertEqual(self.client.get("/api/objective6/ui/secret.txt").status_code, 404)

    def test_old_version_not_ready(self):
        FixtureHandler.mode = "old"
        self.assertEqual(self.client.get("/api/objective6/status").json()["status"], "incompatible")

    def test_request_values_forwarded_byte_for_byte(self):
        raw = b'{"action":"simulation_archive","baseline_id":"ARCH_108341","tas_delta_kt":2.5,"saf_fraction":0.15,"live":true}'
        r = self.client.post("/api/objective6/action", content=raw, headers={"Content-Type":"application/json"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(FixtureHandler.calls[-1], ("POST", "/api/action", raw))
        self.assertEqual(r.json()["echo"], json.loads(raw))

    def test_rejections_and_limit(self):
        r = self.client.post("/api/objective6/action", json={"action":"invalid"})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(FixtureHandler.calls, [])
        r = self.client.post("/api/objective6/action", content=b"x"*20001)
        self.assertEqual(r.status_code, 413)
        self.assertEqual(FixtureHandler.calls, [])
        r = self.client.post("/api/objective6/action", json={"action":"history_remove","report_id":TOKEN})
        self.assertEqual(r.status_code, 400)
        self.assertIn("introuvable", r.json()["error"])

    def test_downloads_and_fixed_paths(self):
        for kind,content in [("pdf",b"%PDF-fixture"),("csv",b"fixture;value\n")]:
            r = self.client.get(f"/api/objective6/reports/{kind}/{TOKEN}")
            self.assertEqual(r.content,content)
            self.assertIn("attachment",r.headers["content-disposition"])
        self.assertEqual(self.client.get("/api/objective6/reports/pdf/fake").status_code, 404)
        self.assertEqual(self.client.get("/api/objective6/assets/other.png").status_code, 404)
        self.assertEqual(self.client.get("/api/objective6/assets/xai.png").content,b"fixture image bytes")
        self.assertEqual(self.client.get("/api/objective6/data").json()["kpis"],{})

    def test_non_local_origin_denied(self):
        for method,path in [("GET","/api/objective6/status"),("POST","/api/objective6/action")]:
            r=self.client.request(method,path,headers={"Origin":"http://example.com"},json={"action":"history_list"} if method=="POST" else None)
            self.assertEqual(r.status_code,403)
        self.assertEqual(FixtureHandler.calls,[])

    def test_no_sidecar_explicit_unavailable(self):
        self.server.shutdown()
        self.server.server_close()
        r=self.client.get("/api/objective6/status")
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["status"],"unavailable")
        self.assertEqual(self.client.get("/api/objective6/data").status_code,503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
