"""pytest keeps its temporary files in .cache/, which a fresh clone does not have yet."""
from pathlib import Path


def pytest_configure(config):
    (Path(__file__).parent / ".cache").mkdir(exist_ok=True)
