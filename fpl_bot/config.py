import os

# ------------------------------------------------------------------------------
# Project Root
# ------------------------------------------------------------------------------
# Absolute paths, so scripts work from any working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")          # generated files (git-ignored)
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")           # source data (tracked)
INDEX_DIR = os.path.join(DATA_DIR, "index")
LOG_DIR = os.path.join(DATA_DIR, "logs")
for _dir in (INDEX_DIR, LOG_DIR):
    os.makedirs(_dir, exist_ok=True)

# ------------------------------------------------------------------------------
# Database Configuration
# ------------------------------------------------------------------------------
# Absolute path to the SQLite database
DB_NAME = os.path.join(DATA_DIR, "fpl_data.db")

# Table definitions
SOURCE_TABLE = "historical_gameweek_data"
DESTINATION_TABLE = "historical_player_data"

# Raw per-gameweek CSVs used to build the historical tables
HISTORICAL_DATA_DIR = os.path.join(RAW_DATA_DIR, "historical_gw")

# ------------------------------------------------------------------------------
# FPL Domain Constants
# ------------------------------------------------------------------------------
# FPL API 'element_type' -> position label
POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# ------------------------------------------------------------------------------
# Model Configuration
# ------------------------------------------------------------------------------
# The specific quantized LLM from Hugging Face optimized for MLX (Apple Silicon)
# Option A: mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
# Option B: mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit (Current Selection)
MODEL_NAME = "mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit"

# Generation settings. R1 distills spend hundreds to a few thousand tokens reasoning
# before answering, so the budget must cover thought + answer. DeepSeek recommends
# temperature 0.5-0.7 (0.6) and top_p 0.95; greedy decoding tends to loop endlessly.
MAX_NEW_TOKENS = 4096
TEMPERATURE = 0.6
TOP_P = 0.95

# Hybrid models (Qwen3.x, Gemma 4) can switch reasoning on/off through their chat
# template. None keeps the template's default; templates without the switch ignore it.
ENABLE_THINKING = None

# Sentence-transformer model for semantic embeddings
# 'all-MiniLM-L6-v2' is chosen for its balance of speed and accuracy
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ------------------------------------------------------------------------------
# Vector Store (FAISS)
# ------------------------------------------------------------------------------
# Paths for the FAISS index and associated artifacts
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss_index.bin")
DOCUMENTS_PATH = os.path.join(INDEX_DIR, "documents.pkl")
METADATA_PATH = os.path.join(INDEX_DIR, "metadata.pkl")

# ------------------------------------------------------------------------------
# External API
# ------------------------------------------------------------------------------
FPL_API_URL = "https://fantasy.premierleague.com/api/"

# ------------------------------------------------------------------------------
# Retrieval Settings
# ------------------------------------------------------------------------------
# Number of documents to retrieve from FAISS context
TOP_K_RESULTS = 10
