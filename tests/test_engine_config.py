import pytest

from visionforge.catalog import ModelError
from visionforge.engine import Engine


def test_explicit_unavailable_default_fails(monkeypatch):
    monkeypatch.setenv("VF_DEFAULT_MODEL", "invalid")
    with pytest.raises(ModelError, match="VF_DEFAULT_MODEL"):
        Engine(enabled=("nanodet-plus",))


def test_operator_can_enable_subset(monkeypatch):
    monkeypatch.delenv("VF_DEFAULT_MODEL", raising=False)
    assert Engine(enabled=("nanodet-plus",)).default == "nanodet-plus"


@pytest.mark.parametrize("kwargs", [{"enabled": ()}, {"threads": 0}, {"cache_size": 0}])
def test_invalid_configuration_does_not_silently_fallback(kwargs):
    with pytest.raises(ModelError):
        Engine(**kwargs)
