Ollama context management

est une application voir un dashboard qui permet aux utilisateurs de modèles locaux type ollama ou tout autre GGuf en local de calculer automatiquement la fenetre contextuelle maximale qu'ils peuvent allouer à leurs modèles sur le configuration.

FONCTIONNALITES

Disponibles:

*Interface de navigation
*Detection des modèles ollama disponibles
*Affichage des metadonnées d'un modèle
*Determination de l'architecture d'un modèle x
*Calcul du Kvbt selon l'architecture puis calcul du kv cache en fonction de la fenetre contextuelle voulue
*Deduction de la capacité mémoire du dit kv cache pour un modèle et calcul total de l'espace mémoire de l'inférence puis info a l'user du max num_ctx possible pour sa configuration

Future :

*Recherche internet directe pour le téléchargement des modèles
*Connection à l'api Hugging Face pour la recherche sur le HUB


STACK TECHNIQUE :

| Composant | Technologie |
|---|---|
| Front | NiceGUI |
| Backend | Python, FastAPI, Uvicorn |
| Versionning | Git, GitHub |
| Gestion des modèles locaux | Ollama |
| Conteneurisation | Docker |

Architecture: 

```text
Ollama_context_management/
├── backend/
│   ├── __init__.py
│   ├── api.py
│   ├── config.py
│   ├── exception_classes.py
│   ├── model_architecture.py
│   ├── model.py
│   └── ollama_handler.py
├── tests/
├── app.py            # point d'entrée
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```


Diagramme de classes :

```mermaid
classDiagram
    direction TB
    class OllamaHandler {
        +url
        +get_model_list()
        +check_model(nom)
        +get_model_metadata(nom)
        +get_taille(nom)
    }
    class Model {
        +nom_model
        +taille_model
        +architecture
        +block_count
        +head_count_kv
        +attention_key_length
        +n_att_layers
        +context_length
        +set_architecture()
        +get_kv_cache(num_ctx)
        +calcul_max_num_ctx(gpu, marge)
    }
    class Architecture {
        <<abstract>>
        +get_kvbt(model)
    }
    class FullAttention
    class Hybride
    class HybrideNAtt
    OllamaHandler ..> Model : fournit dictionnaire et taille
    Model *-- Architecture : possède
    Architecture <|-- FullAttention
    Architecture <|-- Hybride
    Architecture <|-- HybrideNAtt
    Architecture ..> Model : lit ses infos
    note for FullAttention "head_count_kv entier, pas de n_att_layers"
    note for Hybride "head_count_kv est un tableau"
    note for HybrideNAtt "head_count_kv entier, n_att_layers présent"
```


Flux de calcul :

```mermaid
flowchart TD
    U(["Utilisateur : nom du modèle"]) --> C{"check_model(nom)"}
    C -->|"non"| E(["Erreur : modèle introuvable"])
    C -->|"oui"| MD["get_model_metadata(nom) : dictionnaire"]
    C -->|"oui"| TA["get_taille(nom) : taille"]
    MD --> M["Création de Model : block_count, head_count_kv, attention_key_length, context_length, n_att_layers si full_attention_interval"]
    TA --> M
    M --> S{"set_architecture() : présence et type de head_count_kv et n_att_layers"}
    S -->|"tableau"| H["Hybride"]
    S -->|"entier avec n_att_layers"| HN["HybrideNAtt"]
    S -->|"entier sans n_att_layers"| F["FullAttention"]
    S -->|"absent"| X["Cas à gérer"]
    H --> K["get_kvbt(model) : l'architecture lit les infos de Model"]
    HN --> K
    F --> K
    K --> KV["get_kv_cache(num_ctx) = kvbt × num_ctx"]
    KV --> L{"taille + kv_cache + marge ≤ VRAM libre du GPU (à venir) ?"}
    L -->|"oui"| N["num_ctx suivant, plafonné à context_length"]
    N --> KV
    L -->|"non"| R(["Retourne le dernier num_ctx valide"])
```