"""Central configuration helper.

Reads secrets from environment variables (.env locally) **or** Streamlit
secrets (Streamlit Community Cloud). Tools call :func:`get_secret` at runtime
so keys added to the Streamlit dashboard are picked up without code changes.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# True when a Streamlit secrets file exists but could not be parsed.
_secrets_parse_error = False


def _clean(value, name: str = "") -> str:
    """Strip whitespace/quotes and tolerate pasted ``NAME=value`` strings."""
    text = str(value or "").strip()

    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()

    # Allow pasting a whole line like: GROQ_API_KEY=gsk_...
    if "=" in text:
        prefix, rest = text.split("=", 1)
        if prefix.strip().upper() == name.upper():
            text = rest.strip().strip('"').strip("'").strip()

    return text.strip()


def get_secret(name: str, default: str = "") -> str:
    """Return a config value from the environment or Streamlit secrets."""
    global _secrets_parse_error

    value = _clean(os.getenv(name, ""), name)
    if value:
        return value

    try:
        import streamlit as st

        secrets = st.secrets

        if name in secrets:
            return _clean(secrets[name], name)

        # Be forgiving about lowercase keys (groq_api_key).
        for key in secrets:
            try:
                if str(key).strip().upper() == name.upper():
                    return _clean(secrets[key], name)
            except Exception:
                continue
    except ImportError:
        return default
    except Exception as exc:
        # A missing secrets file is normal (CLI / local runs). Anything else
        # means the TOML is malformed -> flag it for the UI.
        if type(exc).__name__ not in ("StreamlitSecretNotFoundError", "FileNotFoundError"):
            _secrets_parse_error = True

    return default


def secrets_parse_error() -> bool:
    """True when a present Streamlit secrets file could not be parsed."""
    return _secrets_parse_error
