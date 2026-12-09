"""scripts/wait_for_version.py, run as the CI deploy job runs it, against a local HTTP server."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from so_tagger.config import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "wait_for_version.py"


@pytest.fixture
def server():
    """/health answers the queued (status, version) pairs in turn, then repeats the last one."""
    responses = []

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            status, version = responses.pop(0) if len(responses) > 1 else responses[0]
            body = json.dumps({"status": "ok", "model": "tfidf_logreg", "version": version})
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", responses
    httpd.shutdown()


def wait_for(url, version, timeout="2"):
    return subprocess.run(
        [sys.executable, SCRIPT, url, version, "--timeout", timeout, "--interval", "0.1"],
        capture_output=True,
        text=True,
    )


def test_succeeds_when_the_url_serves_the_expected_version(server):
    url, responses = server
    responses.append((200, "20261207-101612"))

    result = wait_for(url, "20261207-101612")

    assert result.returncode == 0, result.stderr
    assert "20261207-101612" in result.stdout


def test_waits_through_cold_start_and_the_previous_version(server):
    url, responses = server
    responses.extend([(503, None), (200, "20261207-101612"), (200, "20261209-121940")])

    result = wait_for(url + "/", "20261209-121940")

    assert result.returncode == 0, result.stderr


def test_fails_when_the_version_never_shows_up(server):
    url, responses = server
    responses.append((200, "20261207-101612"))

    result = wait_for(url, "20261209-121940", timeout="0.5")

    assert result.returncode == 1
    assert "20261209-121940" in result.stderr and "20261207-101612" in result.stderr


def test_fails_when_nothing_answers():
    result = wait_for("http://127.0.0.1:9", "20261207-101612", timeout="0.5")

    assert result.returncode == 1
    assert "20261207-101612" in result.stderr
