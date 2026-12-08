from pathlib import Path

import pytest
import yaml

KOK = Path(__file__).resolve().parents[1]
ORNEK_YAML = KOK / "config" / "ornek_proje.yaml"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def ornek_sozluk() -> dict:
    """Örnek YAML'ın her testte yeniden okunan (değiştirilebilir) kopyası."""
    return yaml.safe_load(ORNEK_YAML.read_text(encoding="utf-8"))
