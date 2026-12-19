import os 
from dotenv import load_dotenv

load_dotenv() #Loading env variables when neccersay

APP_NAME = "Ollama_context_manager"
APP_VERSION = "0.1.0" #Majeur.mineur.feature

#Ollama variables
OLLAMA_URL = "http://localhost:11434"
OLLAMA_FLASH_ATTENTION = "f16" #by default could be changed