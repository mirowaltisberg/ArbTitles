from pathlib import Path
import yaml


DEFAULTS = {
    "model": "Flurin17/whisper-large-v3-turbo-swiss-german",
    "claude_model": "claude-haiku-4-5-20251001",
    "polish": True,
}


def load_config() -> dict:
    """Load config from YAML file, falling back to defaults."""
    config = dict(DEFAULTS)

    config_path = _find_config_file()
    if config_path:
        with open(config_path) as f:
            user_config = yaml.safe_load(f) or {}
        config.update(user_config)

    return config


def _find_config_file() -> Path | None:
    """Search for config file: local first, then global."""
    local = Path(".arbtitles.yml")
    if local.exists():
        return local

    global_path = Path.home() / ".config" / "arbtitles" / "config.yml"
    if global_path.exists():
        return global_path

    return None
