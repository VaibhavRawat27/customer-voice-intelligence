"""Central configuration for the AI-Powered Customer Voice Intelligence Platform."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
SQL_DIR = BASE_DIR / "sql"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
MODELS_DIR = ARTIFACTS_DIR / "models"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
DOCS_DIR = BASE_DIR / "docs"

SUPPLIED_VOICE_CSV = RAW_DATA_DIR / "customer_voice_supplied.csv"
WAREHOUSE_DB_PATH = WAREHOUSE_DIR / "customer_voice.db"
SCHEMA_SQL_PATH = SQL_DIR / "schema.sql"

RANDOM_SEED = 42
SLA_THRESHOLD_HOURS = 24.0
HIGH_VALUE_MRR_THRESHOLD = 250.0
COMPLETENESS_THRESHOLD_PCT = 98.0

PROFANITY_LIST = [
    "fuck",
    "bastard",
    "asshole",
    "idiot",
    "shit",
    "damn",
    "crap",
]


def ensure_directories() -> None:
    """Create all project data, warehouse, and artifact directories."""
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        WAREHOUSE_DIR,
        REPORTS_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
        DOCS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
