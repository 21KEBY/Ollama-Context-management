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

COMPOSANT | TECH

FRONT       NICE_GUI  
BACKEND     Python, FastAPI,Uvcorn
Versionning Git,github
Gestion des modèles locaux  OLLAMA
Conteneurisation    Docker

Architecture: 

Ollama_context_management/
├── frontend/
├── backend/
│   ├── api.py
│   ├── config.py
│   ├── hardware.py
│   ├── sources.py
│   └── calculator.py
├── tests/
├── app.py            # point d'entrée
├── Dockerfile
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md


Archi système :

1 classe pour la configuration gpu 
1 classe pour les calculs kvbt et kvcache
1 classe pour la gestion de requettes ollama 

Un bouton « Vérifier » qui charge le modèle avec le num_ctx calculé, puis interroge /api/ps

*HardwareDetector* : VRAM libre, avec une saisie manuelle en secours (NVIDIA, AMD et Apple se détectent différemment).
*OllamaSource* et *GGUFSource* : les deux renvoient le même objet ModelSpec.
*MemoryCalculator* : du calcul pur, sans réseau ni GPU, donc facile à tester.