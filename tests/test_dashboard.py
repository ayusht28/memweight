"""Demo data, one-command app pieces and the dashboard's real JavaScript."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from memweight.__main__ import DEMO_DB, demo_config, main
from memweight.api import create_app
from memweight.config import Config
from memweight.demo import DEMO_MEMORIES, load_demo
from memweight.embeddings import HashEmbedder
from memweight.service import MemoryService
from memweight.store import Store

NOW = 1_800_000_000.0
HARNESS = Path(__file__).with_name("dashboard_harness.js")


@pytest.fixture
def service() -> MemoryService:
    return MemoryService(Store(), HashEmbedder(), Config(min_relevance=0.0))


def test_demo_loads_once(service):
    assert load_demo(service, now=NOW) == len(DEMO_MEMORIES)
    assert load_demo(service, now=NOW) == 0
    memories = service.store.list_memories(status=None)
    assert len(memories) == len(DEMO_MEMORIES)
    assert sum(m.status == "quarantined" for m in memories) == 1
    assert not any("sam.demo@example.com" in m.text for m in memories)
    report = service.run_forgetting(now=NOW, dry_run=True)
    assert report.deleted or report.shortened  # the cleanup button has work to show


def test_demo_uses_its_own_database(monkeypatch):
    monkeypatch.setenv("MEMWEIGHT_DB", "/somewhere/else.db")
    assert demo_config().db_path == str(DEMO_DB)


def drive(client: TestClient) -> dict:
    """Answer the harness's requests from the real API until it reports."""
    process = subprocess.Popen(
        ["node", str(HARNESS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        for line in process.stdout:
            message = json.loads(line)
            if "done" in message:
                return message["done"]
            assert "failed" not in message, message["failed"]
            request = message["request"]
            response = client.request(
                request["method"], request["url"],
                headers=request["headers"], content=request["body"],
            )
            reply = {"status": response.status_code, "body": response.json()}
            process.stdin.write(json.dumps(reply) + "\n")
            process.stdin.flush()
        raise AssertionError("harness ended without a result")
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_buttons_and_forms(service):
    load_demo(service, now=NOW)
    out = drive(TestClient(create_app(service, clock=lambda: NOW)))
    total = len(DEMO_MEMORIES)

    assert len(out["start"]["rows"]) == total and not out["start"]["error"]
    assert "test mode" in out["health"]
    assert len(out["compare"]) == 4
    assert "What food should I avoid?" in out["relevanceNote"]
    assert "<b>mango</b>" in out["addResult"]  # shown as plain text
    assert len(out["added"]["rows"]) == total + 1
    assert "Held back: not sent" not in out["released"]
    assert len(out["deleted"]["rows"]) == total
    assert "painting" in out["chat"] and "no language model" in out["chat"]
    assert out["applyEnabled"] and "Would be deleted" in out["preview"]
    assert out["applied"].startswith("Done.")
    assert len(out["end"]["rows"]) < total + 1 and not out["end"]["error"]
    assert out["example"] == "What food should I avoid?"
    assert out["theme"] == "Theme: dark"
    assert out["corrected"].startswith("Corrected")
    assert any("vegetarian" in row and "Restore" in row for row in out["replaced"])
    assert "no visible characters" in out["refused"]


def test_dashboard_never_builds_html_from_strings():
    script = (HARNESS.parent.parent / "memweight" / "web" / "app.js").read_text()
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert risky not in script


def test_one_command_start_and_reset(monkeypatch, tmp_path):
    import uvicorn

    served = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: served.append(options))
    monkeypatch.setattr("memweight.__main__.DEMO_DB", tmp_path / "demo.db")
    monkeypatch.setenv("MEMWEIGHT_EMBEDDER", "hash")
    main([])
    main(["--reset"])
    assert [options["host"] for options in served] == ["127.0.0.1", "127.0.0.1"]
    store = Store(str(tmp_path / "demo-hash.db"))
    assert len(store.list_memories(status=None)) == len(DEMO_MEMORIES)
    store.close()
