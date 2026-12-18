from backend.ollama_handler import OllamaHandler

if __name__ == "__main__" :
    object = OllamaHandler()
    print(object.list_models())
