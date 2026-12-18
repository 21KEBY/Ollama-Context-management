import ollama
import types

from ollama_handler import OllamaHandler

from model_architecture import FullAtt_architecture,HybridAtt_architecture

class OllamaModel():

    def __init__(self,kvbt_dic:dict) :
        self.model_name = kvbt_dic.get('model',{})
        self.arch_prefix = kvbt_dic.get("arch_prefix",{})
        self.model_architecture = kvbt_dic.get("architecture")
        self.block_count = kvbt_dic.get(f"{self.arch_prefix}.block_count")
        self.head_count_kv = kvbt_dic.get(f"{self.arch_prefix}.attention.head_count_kv")
        self.key_length = kvbt_dic.get(f"{self.arch_prefix}.attention.key_length")

    def get_model_kv_cache(self,num_ctx:int):
        "Retourne le Kv cache d'un modèle"
        #get kvbt de l'archi
        if isinstance(self.model_architecture,FullAtt_architecture):
            kbvt = self.model_architecture.Kvbt_calculus(self.block_count,self.head_count_kv,self.key_length)
            kvcache = kbvt * num_ctx
            kvcache = kvcache /(1024*1024)
            print(f"For a {num_ctx} contexte window, {self.model_name} Kvcache is {kvcache} MiB")
            return kvcache
        
        if isinstance(self.model_architecture,HybridAtt_architecture):
            kbvt = self.model_architecture.Kvbt_calculus(self.head_count_kv,self.key_length)
            kvcache = kbvt * num_ctx
            kvcache = kvcache /(1024*1024)
            print(f"For a {num_ctx} contexte window, {self.model_name} Kvcache is {kvcache} MiB")
            return kvcache

    def calcul_max_num_ctx(self):
        "Caclul la valeur max de num ctx pour un kv cache tel que memory breakdown rentre dasn la ram du GPU"
            

if __name__ == "__main__" :
    object = OllamaHandler()
    archi = object.get_model_metadata_and_archi('bonsai-2:9b')
    result = object.get_model_metadata_for_KVBT('bonsai-2:9b', archi)

    model = OllamaModel(result)
    kv_cache = model.get_model_kv_cache(4096)

#
#{
# 'model': 'bonsai-2:9b', 'architecture': '', 'qwen35.block_count': 32, 
# 'qwen35.attention.head_count_kv': 4, 'qwen35.attention.key_length': 256
#}