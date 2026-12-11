# Reconnaissance des panneaux routiers — GTSRB

Projet académique de **Computer Vision / Deep Learning** pour la reconnaissance automatique des panneaux routiers sur le dataset **German Traffic Sign Recognition Benchmark (GTSRB, 43 classes)**.

Le projet inclut un pipeline complet : préparation des données, prétraitement, entraînement de modèles (CNN personnalisé et ResNet18), évaluation scientifique, analyse de robustesse, application Streamlit et mode caméra live via navigateur mobile (ngrok/HTTPS).

> **Important :** les métriques affichées dans le dépôt ne doivent provenir que d'exécutions réelles. Si un modèle/métrique est absent, lancez les scripts fournis pour les générer.

## 1. Contexte et problématique

La reconnaissance fiable des panneaux routiers est un composant clé des systèmes d'aide à la conduite (ADAS) et de la perception pour véhicules intelligents. La variabilité des conditions (éclairage, flou, bruit, météo, distance, capteur) rend la tâche difficile. Ce projet vise à construire un prototype académique reproductible pour classifier un panneau parmi 43 classes GTSRB.

## 2. Objectifs

- Charger et prétraiter correctement GTSRB (train/val/test officiel).
- Entraîner et comparer au moins deux architectures : **CNN personnalisé** et **ResNet18**.
- Évaluer avec des métriques scientifiques (accuracy, precision/recall/F1 macro, matrice de confusion, rapport de classification, top-k, temps d'inférence).
- Analyser la robustesse face à des perturbations.
- Fournir une application Streamlit utilisable pour démonstration, y compris caméra live via smartphone/ngrok.

## 3. Architecture du projet

```text
traffic-sign-recognition/
├── app/
│   ├── streamlit_app.py        # Interface Streamlit
│   ├── camera.py               # Traitement vidéo WebRTC
│   └── components/
├── data/
│   ├── README.md
│   ├── raw/                    # GTSRB (non versionné)
│   └── processed/              # Artefacts optionnels (non versionné)
├── docs/
│   └── references.md
├── models/
│   ├── README.md
│   └── best_model.pt           # Généré par entraînement (non versionné)
├── notebooks/
│   └── exploratory_analysis.ipynb
├── results/
│   ├── README.md
│   ├── metrics/                # CSV/JSON générés
│   └── figures/                # PNG générés
├── src/
│   ├── config.py               # Chargement config.yaml + chemins
│   ├── seed.py                 # Seed + device CUDA/CPU
│   ├── data_loader.py          # Chargement GTSRB, split, DataLoaders
│   ├── preprocessing.py        # Prétraitement + augmentation + Dataset
│   ├── model.py                # CustomCNN + ResNet18
│   ├── train.py                # Entraînement
│   ├── evaluate.py             # Évaluation test officiel
│   ├── predict.py              # Inférence unitaire/batch simple
│   └── robustness.py           # Robustesse aux perturbations
├── class_names.json
├── config.yaml
├── requirements.txt
└── README.md
```

## 4. Dataset GTSRB

- **Nom** : German Traffic Sign Recognition Benchmark (GTSRB)
- **Source officielle** : https://benchmark.ini.rub.de/gtsrb_dataset.html
- **Classes** : 43
- **Formats** : PNG/PPM (selon version)

### Structure attendue

Placez les données extraites dans `data/raw/` :

```text
data/raw/
├── Meta/
├── Train/
│   ├── 0/
│   ├── 1/
│   └── ...
└── Test/
    ├── 00000.png
    ├── ...
    └── GT-final_test.csv
```

Le fichier `Test/GT-final_test.csv` est **obligatoire** pour l'évaluation officielle. Le loader supporte aussi quelques variantes courantes, mais la structure officielle est recommandée.

## 5. Prétraitement et augmentation

Prétraitement (train/val/test/inférence/caméra) :
- Conversion en RGB
- Redimensionnement `32x32` (configurable)
- CLAHE sur canal L (optionnel, activé par défaut)
- Normalisation :
  - CNN personnalisé : tenseur `[0,1]`
  - ResNet18 : normalisation ImageNet

Augmentation (entraînement uniquement, configurable dans `config.yaml`) :
- Rotation légère
- Translation / scale léger
- Variations luminosité/contraste/saturation

Les transformations évitent de changer la sémantique des panneaux. Le test officiel n'est jamais utilisé pour l'entraînement ni la sélection d'hyperparamètres.

## 6. Modèles

### CNN personnalisé (PyTorch)
- 3 blocs convolutionnels (Conv + BatchNorm + ReLU + Pooling + Dropout)
- Classifieur fully-connected
- Sortie 43 classes

### ResNet18 (torchvision)
- Backbone ResNet18 (poids ImageNet optionnels)
- Tête adaptée à 43 classes
- Même pipeline de données (avec normalisation adaptée)

La sélection du modèle se fait via `config.yaml` ou `--model`.

## 7. Configuration

La configuration centrale est dans `config.yaml` (seed, chemins, taille image, batch size, lr, epochs, modèle, robustesse, caméra). Les scripts chargent cette config et permettent des overrides CLI.

## 8. Installation

### Prérequis
- Python 3.10+ recommandé
- Windows 10/11 (test cible) ; Linux possible
- GPU NVIDIA optionnel (CUDA) pour accélération

### Windows (PowerShell)

```powershell
cd traffic-sign-recognition
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note PyTorch/CUDA (RTX 3050)** : si vous voulez CUDA, installez la roue PyTorch correspondant à votre version CUDA depuis le site officiel PyTorch, puis installez le reste des dépendances. Exemple (à adapter selon votre environnement CUDA) :
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

### Linux (bash)

```bash
cd traffic-sign-recognition
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Entraînement

Depuis la racine du projet :

```powershell
python -m src.train --config config.yaml --model custom_cnn
```

ResNet18 :

```powershell
python -m src.train --config config.yaml --model resnet18 --epochs 15 --batch-size 32
```

Options utiles : `--epochs`, `--batch-size`, `--lr`, `--seed`, `--device cpu|cuda|auto`.

Sorties :
- `models/best_model.pt` (meilleur checkpoint)
- `models/last_checkpoint.pt`
- `results/metrics/training_history*.csv`
- `results/metrics/train_summary_*.json`
- `results/figures/loss.png`, `results/figures/accuracy.png`

## 10. Évaluation (test officiel)

```powershell
python -m src.evaluate --config config.yaml --checkpoint models/best_model.pt
```

Génère :
- `results/metrics/summary.json`
- `results/metrics/classification_report.csv`
- `results/metrics/confusion_matrix.csv`
- `results/metrics/per_class_accuracy_*.csv`
- `results/figures/confusion_matrix*.png`

Métriques : accuracy, precision/recall/F1 macro & weighted, top-3/top-5 accuracy, temps d'inférence moyen, accuracy par classe.

## 11. Robustesse

```powershell
python -m src.robustness --config config.yaml --checkpoint models/best_model.pt
```

Perturbations évaluées (configurables) : luminosité, flou gaussien, bruit gaussien, contraste, compression JPEG. Résultats dans `results/metrics/robustness*.csv` et figures dans `results/figures/`.

## 12. Application Streamlit

Lancer l'application :

```powershell
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

Onglets/pages :
- **Dashboard** : état du projet, modèle chargé, métriques réelles disponibles
- **Prédiction image** : upload image, top-k, confiance, graphique
- **Évaluation** : métriques, rapport, matrice de confusion, accuracy par classe
- **Robustesse** : résultats sauvegardés + test interactif sur image
- **Caméra live** : flux navigateur/WebRTC (smartphone)
- **À propos** : limites et infos projet

## 13. Caméra smartphone via ngrok (prioritaire)

Le mode caméra utilise **la caméra du navigateur** (donc du smartphone), pas la webcam du PC. Streamlit tourne sur le PC, et ngrok expose l'app en HTTPS.

### Étapes (Windows)

1. **Installer ngrok**
   ```powershell
   winget install ngrok.ngrok
   ```
   ou télécharger depuis https://ngrok.com/download

2. **Configurer le token**
   ```powershell
   ngrok config add-authtoken <VOTRE_TOKEN>
   ```

3. **Lancer Streamlit (terminal 1)**
   ```powershell
   streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
   ```

4. **Lancer ngrok (terminal 2)**
   ```powershell
   ngrok http 8501
   ```

5. **Ouvrir l'URL HTTPS ngrok sur le smartphone** (Chrome/Safari), autoriser la caméra.

6. Dans l'app, ouvrir **Caméra live** puis cliquer **Start**.

### Dépannage

- **Caméra non autorisée** : vérifier permissions du navigateur/site. HTTPS obligatoire (ngrok fournit HTTPS).
- **WebRTC ne se connecte pas** : désactiver VPN, tester un autre réseau, vérifier pare-feu, recharger la page.
- **Lenteur/FPS faible** : augmenter `camera.frame_skip` dans `config.yaml`, réduire `camera.max_width`, bonne luminosité.
- **Modèle non chargé** : entraîner un modèle `.pt` (`python -m src.train`).
- **Ngrok URL change** : normal en plan gratuit; relancer et partager la nouvelle URL.

### Sécurité / limites

- URL ngrok publique = accès possible à quiconque la possède (plan gratuit). Ne pas exposer de données sensibles.
- Aucune image caméra n'est stockée par défaut. Le traitement est en mémoire.
- Évitez d'exposer des secrets; `.gitignore` exclut `.env` et secrets Streamlit.

## 14. Technologies

- Python, PyTorch, Torchvision
- OpenCV, NumPy, Pandas, scikit-learn
- Matplotlib, Seaborn
- Streamlit, streamlit-webrtc, av
- PyYAML, Pillow, tqdm

## 15. Limites

- Classification d'image (pas de détection/localisation multi-panneaux en scène complète).
- Performances dépendantes des conditions réelles (météo, occlusion, distance, capteur).
- Softmax non calibré (confiance != probabilité garantie).
- Latence live dépend du réseau, du smartphone et du CPU/GPU du PC.

## 16. Perspectives

- Détection + classification (YOLO/SSD + classifieur).
- Calibration des probabilités (temperature scaling).
- Export ONNX/TensorRT pour embarqué.
- Tests unitaires automatisés et CI.
- Collecte de données terrain et domaine cible.

## 17. Références

Voir `docs/references.md`.

## 18. Auteurs / Groupe

- À compléter par l'équipe projet (noms, rôles, promotion).

---

*Projet académique — les prédictions doivent être validées humainement avant toute décision critique.*
