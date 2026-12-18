import ollama
import requests

from config import BASE_URL

from model_architecture import FullAtt_architecture,HybridAtt_architecture

class OllamaHandler():
    def __init__(self,base_url : str = BASE_URL):
        self.base_url = base_url

    def list_models(self):
        "Retourne la liste des modèles sur le serveur ollama"
        try:
            response = requests.get(f"{BASE_URL}/api/tags")
            models = response.json().get('models',{}) # dictionnary list of models
            models_list = [model.get('name') for model in models]
            return models_list
        except Exception as e:
            return f"Error : {e}"

    def get_model_size(self):
        "Retourne le poids du modèle"
        ...

    def check_model(self,model_name):

        if model_name in self.list_models():
            return True
        else :
            return False


    def get_model_metadata_and_archi(self,model_name):
        "Retourne le attention.head_count_kv d'un modèle "

        payload = {
            "model":model_name,
            "verbose":True
        }

        try:
            response = requests.post(f"{BASE_URL}/api/show",json=payload,timeout=10)
            response.raise_for_status()
            meta_data = response.json().get("model_info",{})
            arch_prefix = meta_data.get("general.architecture")
            attention_head_count_kv = meta_data.get(f"{arch_prefix}.attention.head_count_kv")

            if isinstance(attention_head_count_kv, int) :
                model_architecture = FullAtt_architecture(attention_head_count_kv=attention_head_count_kv)
                print("Fullatt")
                return model_architecture
            
            elif isinstance(attention_head_count_kv, list) :
                model_architecture = HybridAtt_architecture(attention_head_count_kv=attention_head_count_kv)
                print("Hybrid")
                return model_architecture
        
        except requests.exceptions.RequestException as e:
            return f"Error : {e}"

    def get_model_metadata_for_KVBT(self,model_name,architechture:FullAtt_architecture|HybridAtt_architecture):
        "Retourne un dictionnaire des valeurs pour le calcul du kvbt en fonction de l'architecture model"

        full_att_parameters = ["block_count","attention.head_count_kv","attention.key_length"]
        hybrid_att_parameters = ["","attention.head_count_kv","attention.key_length"] #TODO Complete the list 

        payload = {
            "model": model_name,
            "verbose":True
        }

        result = {
            "model":model_name,
        }

        try:
            response = requests.post(f"{BASE_URL}/api/show",json=payload)
            response.raise_for_status()
            meta_data = response.json()["model_info"]
            arch_prefix = meta_data.get("general.architecture")
            result["arch_prefix"] = arch_prefix

            if isinstance(architechture,FullAtt_architecture):
                archi = FullAtt_architecture(attention_head_count_kv=meta_data.get(f"{arch_prefix}.attention.head_count_kv"))
                result["architecture"] = archi
                print("Full Att archi")
                for param in full_att_parameters :
                    key = f"{arch_prefix}.{param}"
                    if key in meta_data :
                        result[key] = meta_data.get(key) 

                return result                  

            elif isinstance(architechture,HybridAtt_architecture):
                archi = HybridAtt_architecture(attention_head_count_kv=meta_data.get(f"{arch_prefix}.attention.head_count_kv"))
                result["architecture"] = archi
                print("Hybrid architecture")
                for param in hybrid_att_parameters :
                    key = f"{arch_prefix}.{param}"
                    if key in meta_data :
                        result[key] = meta_data.get(key) 
                        
                return result  

            else :
                print("Not an instance of LLM architecture")
                return result


        except requests.exceptions.RequestException as e:
            return f"Network Error : {e} "

        except Exception as e:
            return f"Unexpected Error : {e} "
    

if __name__ == "__main__" :
    object = OllamaHandler()
    archi = object.get_model_metadata_and_archi('bonsai-2:9b')
    result = object.get_model_metadata_for_KVBT('bonsai-2:9b', archi)
    print(result)


