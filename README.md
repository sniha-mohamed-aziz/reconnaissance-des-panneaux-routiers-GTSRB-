<<<<<<< HEAD
# Reconnaissance de panneaux routiers — GTSRB

Prototype académique de classification d'images de panneaux routiers sur 43 classes avec OpenCV, CLAHE, TensorFlow/Keras et Streamlit.

> **Important — statut de départ :** ce dépôt contient le code de base. Les modèles, métriques, courbes et résultats doivent être générés en exécutant les scripts. Aucune performance n'est pré-déclarée.

## 1. Prérequis

- Python 3.10 ou 3.11 recommandé
- Git (facultatif)
- Mémoire suffisante pour charger les images en RAM ; le dataset complet peut demander plusieurs Go.
- Les versions compatibles de TensorFlow dépendent du système d'exploitation et de Python.

## 2. Installation sous Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Pour des résultats reproductibles, après validation de l'environnement, figer les versions réellement installées avec :

```powershell
pip freeze > requirements-lock.txt
```

## 3. Télécharger et placer GTSRB

Téléchargez GTSRB depuis le site officiel (https://benchmark.ini.rub.de/gtsrb_dataset.html) ou une source Kaggle documentée. Extrayez les fichiers dans `data/raw/`.

Exemples d'arborescences courantes acceptées par le chargeur :

```text
data/raw/
└── Train/
    ├── 0/
    │   ├── image_0001.png
    │   └── ...
    ├── 1/
    └── ...
```

Le chargeur tente aussi de lire des CSV qui contiennent un chemin d'image et une étiquette `ClassId`, `Class_ID` ou `label`. Les variantes de dataset diffèrent : vérifiez les colonnes et le format réellement téléchargés. Le chargeur initial est un point de départ et doit être ajusté si le dataset possède une organisation différente.

## 4. Lancer l'entraînement

Depuis la racine du projet :

```powershell
python -m src.train
```

Le script :
- charge et prétraite les images ;
- crée une séparation stratifiée entraînement/validation ;
- entraîne un CNN compact ;
- sauvegarde le meilleur modèle dans `models/best_model.keras` ;
- écrit les courbes dans `outputs/figures/` et l'historique dans `outputs/metrics/`.

Le premier entraînement peut prendre un certain temps. Commencez par vérifier le format et le volume du dataset.

## 5. Évaluation et robustesse — attention au split

```powershell
python -m src.evaluate
python -m src.robustness
```

**Important :** les scripts d'évaluation génériques inclus dans cette première version peuvent charger toutes les images étiquetées trouvées sous `data/raw/`. Si le dossier comprend les images d'entraînement, les scores ne représentent pas une évaluation indépendante. Avant de publier les résultats dans le rapport, il faut adapter le chargeur pour utiliser le jeu de test officiel GTSRB uniquement et vérifier qu'aucune image du test n'a servi à l'entraînement. Le test officiel GTSRB peut aussi être fourni avec un CSV d'annotations et des noms de colonnes propres à la version téléchargée.

## 6. Démarrer Streamlit

```powershell
streamlit run app.py
```

L'application accepte une image JPG, JPEG ou PNG et affiche la classe estimée, le score Softmax et les trois premières prédictions. Elle suppose qu'un modèle entraîné existe dans `models/best_model.keras`.

## 7. Prétraitement

Le pipeline :
1. convertit l'image en RGB ;
2. redimensionne à 32 × 32 ;
3. convertit en Lab ;
4. applique CLAHE sur le canal L ;
5. reconvertit en RGB ;
6. normalise les pixels dans [0, 1].

Les mêmes opérations doivent être utilisées en entraînement et en inférence.

## 8. Reproductibilité

- Graine aléatoire par défaut : 42.
- Paramètres centralisés dans `src/config.py`.
- Modèle sauvegardé au format Keras `.keras`.
- Historique d'entraînement et métriques exportés en CSV/JSON.
- Enregistrer les versions des bibliothèques et le matériel utilisé dans le rapport.

Les graines aléatoires ne garantissent pas des résultats strictement identiques sur tous les matériels.

## 9. Limites connues à traiter avant la version finale

- Vérifier la structure exacte de la copie GTSRB téléchargée.
- Isoler strictement le test officiel pour une évaluation sans fuite de données.
- Utiliser les vrais noms des 43 classes plutôt que les libellés génériques fournis.
- Le CNN classe une image de panneau ; la détection/localisation dans une image de rue complète est une extension distincte.
- Mesurer FPS/latence selon un protocole explicite et documenter CPU/GPU.
- Les scores de confiance Softmax ne sont pas des probabilités calibrées.

## 10. Source

- GTSRB : https://benchmark.ini.rub.de/gtsrb_dataset.html
- Streamlit : https://docs.streamlit.io/
=======
# reconnaissance-des-panneaux-routiers-GTSRB-
>>>>>>> d65d885d3fc1c5f2c2863b601c2c8110460b5c89
