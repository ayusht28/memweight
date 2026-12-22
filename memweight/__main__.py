"""The one-command app: load the demo data if needed, then serve the dashboard.

``python -m memweight``          demo database (data/demo-v2.db)
``python -m memweight --reset``  delete the demo database and start fresh
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from collections.abc import Sequence
from pathlib import Path

from memweight.api import create_app
from memweight.config import PROJECT_ROOT, Config, load_config
from memweight.demo import load_demo
from memweight.embeddings import get_embedder
from memweight.service import MemoryService
from memweight.store import Store

# A new name per data format, so an older demo file is never reused.
DEMO_DB = PROJECT_ROOT / "data" / "demo-v2.db"


def demo_config() -> Config:
    """The normal settings, but never the user's own database."""
    config = load_config()
    # One file per text model: a database cannot be reopened with a different one.
    name = DEMO_DB if config.embedder == "minilm" else DEMO_DB.with_stem(f"demo-{config.embedder}")
    return dataclasses.replace(config, db_path=str(name))


def build_service(config: Config, *, now: float) -> MemoryService:
    service = MemoryService(Store(config.db_path), get_embedder(config.embedder), config)
    load_demo(service, now=now)
    return service


def main(argv: Sequence[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="memweight", description=__doc__)
    parser.add_argument("--reset", action="store_true", help="start the demo data afresh")
    args = parser.parse_args(argv)
    config = demo_config()
    if args.reset:
        Path(config.db_path).unlink(missing_ok=True)
    print("Loading the text model and demo data (the first start can take a minute)...")
    service = build_service(config, now=time.time())
    print(f"MemWeight is at http://127.0.0.1:{config.port}  (press Ctrl+C to stop)")
    uvicorn.run(create_app(service), host=config.host, port=config.port,
                access_log=False)


if __name__ == "__main__":
    main()
