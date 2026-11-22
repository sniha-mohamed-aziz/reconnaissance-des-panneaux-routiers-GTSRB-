from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"

IMAGE_SIZE = (32, 32)
NUM_CLASSES = 43
VALIDATION_SIZE = 0.15
RANDOM_SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

MODEL_PATH = MODEL_DIR / "best_model.keras"
CLASS_NAMES_PATH = PROJECT_ROOT / "class_names.json"
