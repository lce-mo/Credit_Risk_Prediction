from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

DOC_DIR = PROJECT_ROOT / "doc"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
EXPERIMENT_NOTES_DIR = EXPERIMENTS_DIR / "notes"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
SUBMISSIONS_DIR = OUTPUTS_DIR / "submissions"
FIGURES_DIR = OUTPUTS_DIR / "figures"

TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "testA.csv"
SAMPLE_SUBMIT_PATH = RAW_DATA_DIR / "sample_submit.csv"
EXPERIMENT_LOG_PATH = EXPERIMENTS_DIR / "experiment_log.csv"

TARGET_COL = "isDefault"
ID_COL = "id"
DATE_COL = "issueDate"
EARLIEST_CREDIT_COL = "earliesCreditLine"
RANDOM_SEED = 2026
N_SPLITS = 5
METRIC = "auc"


def ensure_directories() -> None:
    """Create project-managed output directories, never touching data/raw files."""
    for path in [
        PROCESSED_DATA_DIR,
        EXPERIMENTS_DIR,
        EXPERIMENT_NOTES_DIR,
        NOTEBOOKS_DIR,
        OUTPUTS_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        SUBMISSIONS_DIR,
        FIGURES_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
