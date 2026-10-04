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

Depuis la racine du dépôt (`<env>` : `maze2d-umaze-v1`, `maze2d-medium-v1` ou `maze2d-large-v1`) :

```bash
python script/train.py --env <env> [--steps 1000000]          # entraîne PPO (~17 min par million de pas)
python script/test.py --env <env> [--episodes 10] [--no_render]   # évalue le modèle (fenêtre vue du dessus via WSLg)
python script/record.py --env <env>                           # enregistre 4 épisodes dans video/PPO_<env>.gif
```

- La durée d'un épisode est lue dans D4RL (300 / 600 / 800 pas) : rien à régler à la main.
- `record.py` : options `--episodes`, `--seed`, `--out`, `--model_seed`, `--run`.
- Les autres hyperparamètres sont en haut de `train()` dans `script/train.py`.
- Sorties : journaux CSV dans `PPO_logs/<env>/`, poids dans `PPO_preTrained/<env>/PPO_<env>_1_0.pth`
  (toujours à la racine du dépôt, peu importe le dossier d'où le script est lancé).
- **Attention** : relancer `train.py` sur un labyrinthe écrase le modèle fourni pour ce labyrinthe ;
  changer `run_num_pretrained` dans `train.py` pour le conserver.

## Structure

```
script/          # ppo.py (agent PPO), train.py, test.py, record.py
video/           # PPO_<env>.gif : l'agent entraîné en action, un GIF par labyrinthe
documentation/   # énoncé du projet et proposition (PDF)
PPO_logs/  PPO_preTrained/   # journaux et modèles entraînés fournis
setup_wsl.sh     # installation dans WSL
environment.yml  # environnement conda mti881
```

## Dépannage

- `conda` introuvable : rouvrir le terminal Ubuntu après l'installation de Miniconda.
- « GLEW initalization error » : il faut `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so`
  (déjà défini par `setup_wsl.sh` ; relancer `conda activate mti881`).
- Aucune fenêtre : `echo $DISPLAY` doit afficher `:0` ; sinon utiliser `test.py --no_render` et `record.py`.

## Résultats actuels

Modèles PPO fournis (`PPO_preTrained/<env>/PPO_<env>_1_0.pth`), 1 M pas chacun, seed 1, paramètres par
défaut de `train.py`. Évaluation sur 100 épisodes, sans bruit d'exploration :

| Labyrinthe | Réussite (au but au dernier pas) | Score normalisé D4RL | Vidéo |
|---|---|---|---|
| `maze2d-umaze-v1` | **100 %** | **162,4** | [GIF](video/PPO_maze2d-umaze-v1.gif) |
| `maze2d-medium-v1` | **100 %** | **180,9** | [GIF](video/PPO_maze2d-medium-v1.gif) |
| `maze2d-large-v1` | **51 %** | **122,6** | [GIF](video/PPO_maze2d-large-v1.gif) |

Score normalisé D4RL : 0 = politique aléatoire, 100 = contrôleur « expert » de D4RL (non optimal,
d'où des scores supérieurs à 100).

- **umaze, medium** : l'agent rejoint le but et y reste depuis toutes les cellules de départ.
- **large** : réussit depuis les cellules à 4 cases ou moins du but, environ une fois sur deux entre
  6 et 14 cases, et jamais au-delà de 15 cases. Le taux de réussite plafonne vers 60–70 % dès 400 k pas
  pendant l'entraînement : c'est le problème d'exploration de la récompense éparse que Diffuser vise à
  contourner.

![Agent PPO dans maze2d-medium (vert : agent, rouge : but)](video/PPO_maze2d-medium-v1.gif)

Paramètres clés (choisis par un balayage sur umaze, 5 seeds × 300 k pas) : lots de 4096 pas,
10 époques en mini-lots de 64, GAE (λ = 0,95) avec amorçage à la limite de temps, `gamma = 0.995`.
L'ancien modèle umaze (`..._0_0.pth`, 1200 pas × 80 époques, `gamma = 0.99`) ne réussissait que depuis
les 2 cellules voisines du but (score 18,3).

## Crédits et références

Le code PPO est adapté de [nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch).

- Diffuser (article) : <https://arxiv.org/abs/2205.09991>
- Diffuser (dépôt) : <https://github.com/jannerm/diffuser>
- Tâches D4RL : <https://github.com/Farama-Foundation/d4rl/wiki/Tasks>
- PPO-PyTorch : <https://github.com/nikhilbarhate99/PPO-PyTorch>
