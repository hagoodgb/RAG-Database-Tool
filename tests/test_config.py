from pathlib import Path

from backend.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def test_env_example_matches_code_defaults():
    """Copying .env.example unchanged must not change behavior, and every key in
    it must be a real setting (so the template can't silently drift)."""
    from_example = Settings(_env_file=str(ENV_EXAMPLE))
    defaults = Settings(_env_file=None)
    assert from_example.model_dump() == defaults.model_dump()


def test_env_example_documents_every_setting():
    """The README promises the template lists every setting; a new setting must be added to it."""
    text = ENV_EXAMPLE.read_text().upper()
    missing = [name for name in Settings.model_fields if f"{name.upper()}=" not in text]
    assert not missing, f"settings missing from .env.example: {missing}"


def test_env_example_has_no_secrets():
    text = ENV_EXAMPLE.read_text()
    for line in text.splitlines():
        if line.startswith(("OPENROUTER_API_KEY=", "API_TOKEN=")):
            assert line.split("=", 1)[1].strip() == "", f"secret in template: {line}"
