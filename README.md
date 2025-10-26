# Génération d'images avec un GAN à Attention (SAGAN)

## Description du Projet

Ce projet implémente un **Self-Attention GAN (SAGAN)** pour générer des visages réalistes à partir du dataset CelebA. Le modèle intègre des mécanismes d'attention qui permettent de capturer des dépendances à longue portée dans les images, améliorant ainsi la qualité et la cohérence des détails visuels.

**Note**: Le dataset a été limité à 100,000 images (sur les 202,599 disponibles) pour réduire le temps d'entraînement.

---

## Résultats Visuels

### Images Générées par le SAGAN
![Images finales générées](./generated_images/final_generated_images.png)
*Visages générés après l'entraînement complet du modèle*

### Comparaison Images Réelles vs Générées
![Comparaison réel vs fake](./generated_images/real_vs_fake_comparison.png)
*Haut: Images réelles du dataset CelebA | Bas: Images générées par le SAGAN*

### Progression de la Génération
![Progression](./generated_images/generation_progression.png)
*Évolution de la qualité des images générées à travers les epochs*

### Évolution des Losses
![Graphique des losses](./generated_images/epoch_losses.png)
*Courbes d'apprentissage du générateur (bleu) et du discriminateur (orange)*

### Interpolation dans l'Espace Latent
![Interpolation latente](./generated_images/latent_interpolation.png)
*Transition fluide entre deux visages générés, démontrant la continuité de l'espace latent appris*

---

## Architecture

### Générateur avec Self-Attention
- ConvTranspose2d avec BatchNorm et ReLU
- Résolution de sortie: 64×64 pixels RGB
- Self-Attention à 16×16

### Discriminateur avec Self-Attention
- Conv2d avec BatchNorm et LeakyReLU
- Self-Attention à 16×16
- Hinge Loss pour stabilité

---

## Hyperparamètres

| Paramètre | Valeur |
|-----------|--------|
| Taille d'image | 64×64 |
| Batch size | 128 |
| Epochs | 20 |
| Dimension latente | 128 |
| Learning rate (G/D) | 0.0001 / 0.0004 |

---

## Dépannage

**GPU non détecté**: Vérifier installation CUDA/PyTorch

**CUDA out of memory**: Réduire `BATCH_SIZE` à 64 ou 32

**tqdm bloqué à 0%**: `NUM_WORKERS = 0` (déjà configuré pour Windows)

---

## Installation et Utilisation

### Installation des dépendances
```bash
pip install torch torchvision pillow numpy matplotlib tqdm
```

### Lancement du projet
1. **Placer le dataset**: Copier les images CelebA dans `./img_align_celeba/img_align_celeba/`
2. **Ouvrir le notebook**: `jupyter notebook gan_attention_celeba.ipynb`
3. **Exécuter les cellules**: Dans l'ordre, du haut vers le bas
4. **Consulter les résultats**: Images sauvegardées dans `./generated_images/`

### Reprise après interruption
- Le système sauvegarde automatiquement après chaque epoch
- Pour reprendre: relancer simplement le notebook
- Le checkpoint `last_checkpoint.pth` est détecté automatiquement
- L'entraînement reprend exactement où vous vous êtes arrêté

---

## Structure du Projet

```
gan human/
├── gan_attention_celeba.ipynb    # Notebook principal d'entraînement
├── README.md                      # Documentation (ce fichier)
├── img_align_celeba/             # Dataset CelebA (100,000 images utilisées)
│   └── img_align_celeba/         
├── generated_images/             # Résultats de la génération
│   ├── final_generated_images.png
│   ├── real_vs_fake_comparison.png
│   ├── generation_progression.png
│   ├── epoch_losses.png
│   └── latent_interpolation.png
└── saved_models/                 # Modèles sauvegardés
    ├── last_checkpoint.pth       # Checkpoint pour reprise
    ├── best_model.pth            # Meilleur modèle
    └── sagan_final.pth           # Modèle final
```

---

## Architecture

### Générateur
- ConvTranspose2d avec BatchNorm et ReLU
- Self-Attention à 16×16
- Output: 64×64 RGB

### Discriminateur
- Conv2d avec BatchNorm et LeakyReLU
- Self-Attention à 16×16
- Hinge Loss
