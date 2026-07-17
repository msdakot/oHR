import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sessions")
os.makedirs(DATA_DIR, exist_ok=True)


def _path(session_id: str) -> str:
    return os.path.join(DATA_DIR, f"{session_id}.json")


def save_session(session_id: str, data: dict) -> None:
    with open(_path(session_id), "w") as f:
        json.dump(data, f, indent=2)


def load_session(session_id: str) -> dict:
    with open(_path(session_id)) as f:
        return json.load(f)


def session_exists(session_id: str) -> bool:
    return os.path.exists(_path(session_id))
