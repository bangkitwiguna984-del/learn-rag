import os
from pathlib import Path

ROOT = Path(__file__).parent


def load_env_file(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip()


load_env_file(ROOT / ".env")

DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "rag.db"

CLAUDE_MODEL = "claude-sonnet-5-5"

EMBED_PROVIDER = os.getenv("AWS_REGION", "us-east-1")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
LOCAL_EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 512 if EMBED_PROVIDER == "bedrock" else 384
