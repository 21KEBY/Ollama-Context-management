import typing

BASE_URL = "http://localhost:11434"
OLLAMA_KV_CACHE_TYPE = "f16" # a récupérer automatiquement de la source ollama

BYTES_PER_ELEMENT = {
    "f16": 2.0,
    "q8_0": 34 / 32,   # 1.0625
    "q4_0": 18 / 32,   # 0.5625
}
#cache values for ollama 