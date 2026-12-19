import requests
from config import OLLAMA_URL

class OllamaHandler():

    def __init__(self) :
        self.url = OLLAMA_URL

    def get_model_list(self):
        "Retourne la list des modèles disponibles sur le serveur ollama"
        try :
            request = requests.get(f"{self.url}/api/tags",timeout=10)
            request.raise_for_status()

            data = request.json().get("models")
            models_list = [model.get("name") for model in data]

            return models_list
        
        except requests.RequestException as e:
            return f"{e}"
        ...

    def get_model(self):
        "Retourne si oui ou non le nom du modèle est présent dans les modèles"
        ...

    def get_model_size(self):
        "Retourne la taille du modèle pour les calculs de l'allocation mémoire"
        ...

    def get_model_metadata(self):
        "Retourne les metadonnées du modèle nécéssaires pour le calcul du kv cache"
        ...

if __name__ == "__main__" :
    ...