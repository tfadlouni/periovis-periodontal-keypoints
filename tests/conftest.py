from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--seg-weights", action="store", default=None)


@pytest.fixture
def seg_weights(request: pytest.FixtureRequest) -> Path:
    value = request.config.getoption("--seg-weights")
    if not value:
        pytest.skip("segmentation weights not supplied; use --seg-weights PATH")
    path = Path(value)
    if not path.exists():
        pytest.skip(f"segmentation weights do not exist: {path}")
    return path
