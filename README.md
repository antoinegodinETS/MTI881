# Planification par diffusion versus apprentissage par renforcement classique

Projet de session MTI881 (ÉTS, automne 2026) — Antoine Godin et Olivier Laroche.
Comparaison de Diffuser (planification par diffusion) et d'une baseline PPO sur le labyrinthe
D4RL Maze2D, à récompense éparse (état : position, vitesse et but ; action : force 2D ; récompense 1 au but).

## Prérequis

Windows avec **WSL Ubuntu** (`mujoco-py` ne fonctionne pas sous Windows) et **Miniconda installé dans Ubuntu**.

## Installation

```bash
# 1. Miniconda dans Ubuntu (puis rouvrir le terminal)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 2. Environnement du projet
cd /mnt/c/Users/<vous>/.../MTI881
bash setup_wsl.sh
conda activate mti881    # à chaque nouveau terminal
```

`setup_wsl.sh` demande le mot de passe `sudo`, puis installe les paquets système, MuJoCo 2.1,
l'environnement conda `mti881` et ses variables d'environnement.

Après une modification de `environment.yml` :

```bash
conda env update -n mti881 -f environment.yml --prune
```

## Utilisation

```bash
python train.py                                  # entraîne PPO
python test.py                                   # évalue le modèle (fenêtre vue du dessus via WSLg)
python record.py [sortie.gif] [nb_episodes] [seed]   # enregistre des épisodes en GIF
```

- Sans affichage, mettre `render = False` dans `test.py`.
- Les hyperparamètres (`env_name`, `max_ep_len`, `max_training_timesteps`...) sont en haut de
  `train()` / `test()`. `env_name` : `maze2d-umaze-v1` / `medium-v1` / `large-v1`, avec
  `max_ep_len` de 300 / 600 / 800 respectivement.
- Sorties : journaux CSV dans `PPO_logs/<env>/`, poids dans `PPO_preTrained/<env>/`.
- **Attention** : relancer `train.py` avec les valeurs par défaut écrase le modèle fourni ;
  changer `run_num_pretrained` pour le conserver.

## Structure

```
ppo.py           # agent PPO (PyTorch)
train.py         # entraînement sur D4RL Maze2D
test.py          # évaluation (score normalisé D4RL, taux de réussite)
record.py        # enregistrement d'épisodes en GIF
setup_wsl.sh     # installation dans WSL
environment.yml  # environnement conda mti881
PPO_logs/  PPO_preTrained/   # journaux et modèle entraîné fournis
```

## Dépannage

- `conda` introuvable : rouvrir le terminal Ubuntu après l'installation de Miniconda.
- « GLEW initalization error » : il faut `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so`
  (déjà défini par `setup_wsl.sh` ; relancer `conda activate mti881`).
- Aucune fenêtre : `echo $DISPLAY` doit afficher `:0` ; sinon mettre `render = False` et utiliser `record.py`.

## Résultats actuels

Modèle PPO fourni : `PPO_preTrained/maze2d-umaze-v1/PPO_maze2d-umaze-v1_1_0.pth` (1 M pas, seed 1,
paramètres par défaut de `train.py`). Évaluation sur 100 épisodes, sans bruit d'exploration :

| Mesure | Valeur |
|---|---|
| Réussite (au but au dernier pas) | **100 %**, depuis les 7 cellules de départ |
| Score normalisé D4RL (0 = aléatoire, 100 = expert D4RL) | **162,4** |
| Récompense moyenne (sur 300 possibles) | 247,9 |

Paramètres clés (choisis par un balayage, 5 seeds × 300 k pas) : lots de 4096 pas, 10 époques en
mini-lots de 64, GAE (λ = 0,95) avec amorçage à la limite de 300 pas, `gamma = 0.995`.
L'ancien modèle (`..._0_0.pth`, 1200 pas × 80 époques, `gamma = 0.99`) ne réussissait que depuis
les 2 cellules voisines du but (score 18,3).

## Crédits et références

Le code PPO est adapté de [nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch).

- Diffuser (article) : <https://arxiv.org/abs/2205.09991>
- Diffuser (dépôt) : <https://github.com/jannerm/diffuser>
- Tâches D4RL : <https://github.com/Farama-Foundation/d4rl/wiki/Tasks>
- PPO-PyTorch : <https://github.com/nikhilbarhate99/PPO-PyTorch>
