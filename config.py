# config.py
import os
from pathlib import Path

# Diretório base do projeto
BASE_DIR = Path(__file__).parent.resolve()

# Definição dos diretórios
DATA_DIR = BASE_DIR / "data"
PROCESS_DIR = BASE_DIR / "to_process"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
LOG_FILE = BASE_DIR / "processed_files.log"

# Configurações dos modelos
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# Configurações da API
API_HOST = "127.0.0.1"
API_PORT = 8080

# Garante que os diretórios existam
for path in [DATA_DIR, PROCESS_DIR, VECTOR_DB_DIR]:
    path.mkdir(exist_ok=True)