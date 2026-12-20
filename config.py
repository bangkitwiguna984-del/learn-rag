import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "rag.db"

CLAUDE_MODEL = "claude-sonnet-5-5"

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
EMBED_DIM = 512
