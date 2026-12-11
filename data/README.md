# Data

Ce dossier contient les données du projet.

## Structure attendue

- `raw/` : données GTSRB brutes (non versionnées)
- `processed/` : artefacts dérivés optionnels (non versionnés)

## GTSRB

Télécharger depuis la source officielle : https://benchmark.ini.rub.de/gtsrb_dataset.html

Placer les fichiers extraits sous `data/raw/` en conservant la structure officielle, par exemple :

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

Le fichier `Test/GT-final_test.csv` est requis pour l'évaluation officielle.
