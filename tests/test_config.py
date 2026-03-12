import os
from pathlib import Path
from arbtitles.config import load_config

DEFAULTS = {
    "model": "Flurin17/whisper-large-v3-turbo-swiss-german",
    "claude_model": "claude-haiku-4-5-20251001",
    "polish": True,
}


def test_defaults_when_no_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config["model"] == DEFAULTS["model"]
    assert config["claude_model"] == DEFAULTS["claude_model"]
    assert config["polish"] is True


def test_local_config_overrides_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / ".arbtitles.yml"
    config_file.write_text("model: openai/whisper-large-v3\npolish: false\n")
    config = load_config()
    assert config["model"] == "openai/whisper-large-v3"
    assert config["polish"] is False
    assert config["claude_model"] == DEFAULTS["claude_model"]  # unchanged


def test_global_config_used_when_no_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    global_dir = tmp_path / ".config" / "arbtitles"
    global_dir.mkdir(parents=True)
    (global_dir / "config.yml").write_text("claude_model: claude-sonnet-4-20250514\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    config = load_config()
    assert config["claude_model"] == "claude-sonnet-4-20250514"
