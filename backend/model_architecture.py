import ollama
import os


from config import OLLAMA_KV_CACHE_TYPE,BYTES_PER_ELEMENT

num_ctx = 1024

def get_OLLAMA_KV_CACHE_TYPE_value(ollama_kv_cache_value):
    try :
        bytes_per_element = BYTES_PER_ELEMENT[ollama_kv_cache_value]
        return bytes_per_element
    except KeyError:
        raise ValueError(f"Type de cache inconnu : {ollama_kv_cache_value}.Valeur possibles : {list(BYTES_PER_ELEMENT)}")

class ModelArchitecture():
    def __init__(self,attention_head_count_kv) :
        self.attention_head_count_kv = attention_head_count_kv

    def get_head_count_kv(self):
        return self.attention_head_count_kv


class FullAtt_architecture(ModelArchitecture):
    def __init__(self,attention_head_count_kv:int) :
        super().__init__(attention_head_count_kv)

    def get_att_head_count_kv(self):
        return self.attention_head_count_kv

    def Kvbt_calculus(self,block_count,head_count_kv,attention_key_length):
        "Retourne le Kvbt pour un modèle de fullAtt"
        Kvbt = 2 * block_count * head_count_kv * attention_key_length * get_OLLAMA_KV_CACHE_TYPE_value(OLLAMA_KV_CACHE_TYPE)
        return Kvbt

class HybridAtt_architecture(ModelArchitecture):
    def __init__(self, attention_head_count_kv:list) :
        super().__init__(attention_head_count_kv)

    def get_att_head_count_kv(self):
        return self.attention_head_count_kv

    def Kvbt_calculus(self,head_count_kv,attention_key_length):
        "Retourne le Kvbt pour un modèle d'att Hybride"
        n_att_layers = len(head_count_kv) - head_count_kv.count(0)
        Kvbt = 2 * n_att_layers * head_count_kv * attention_key_length * get_OLLAMA_KV_CACHE_TYPE_value(OLLAMA_KV_CACHE_TYPE)
        return Kvbt

