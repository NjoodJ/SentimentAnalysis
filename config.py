from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "IMDB Dataset.csv"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 100_000
