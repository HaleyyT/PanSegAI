"""Smoke tests for the installed package."""


def test_pansegai_imports() -> None:
    import pansegai

    assert pansegai is not None
