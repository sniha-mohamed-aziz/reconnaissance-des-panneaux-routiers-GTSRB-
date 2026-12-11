# Models

Ce dossier contient les checkpoints et métadonnées de modèles.

- Les poids volumineux (`*.pt`, `*.pth`, `*.keras`) ne doivent pas être commités.
- `best_model.pt` : meilleur checkpoint PyTorch (généré par l'entraînement).
- `last_checkpoint.pt` : dernier checkpoint (optionnel).
- `best_model.keras` : ancien modèle TensorFlow/Keras conservé pour compatibilité historique si présent.

Les fichiers de modèle sont générés localement par `python -m src.train`.
