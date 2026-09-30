# Planification par diffusion versus apprentissage par renforcement classique

Projet de session MTI881 (ÉTS, automne 2026) — Antoine Godin et Olivier Laroche.

Ce projet compare deux façons de faire naviguer un agent dans un labyrinthe 2D où la
récompense est rare (on ne reçoit un signal qu'en atteignant le but) :

- **Diffuser** (Janner et al., 2022) : un modèle de diffusion apprend la distribution de
  *trajectoires entières*, puis génère un plan par débruitage, conditionné sur l'état de départ
  et le but (comme de l'« inpainting » d'image).
- **Un agent RL classique** (baseline, PPO pour l'instant) : apprend une politique pas à pas
  à partir des récompenses observées.

Environnement : **Maze2D de D4RL** (`maze2d-umaze-v1`, `maze2d-medium-v1`, `maze2d-large-v1`,
voir le [wiki D4RL](https://github.com/Farama-Foundation/d4rl/wiki/Tasks)), le même que celui
utilisé par Diffuser, puis une variante multi-objectifs (Multi2D) où l'agent doit passer par
plusieurs points avant le but final.

## Objectifs et questions de recherche

Objectif principal : implémenter un planificateur par diffusion et comparer sa performance à
celle d'un agent RL classique sur une tâche de navigation.

1. Le planificateur par diffusion atteint-il une performance comparable ou supérieure à un
   agent RL classique ?
2. Généralise-t-il mieux à des configurations d'objectifs jamais vues ?
3. Peut-il représenter plusieurs trajectoires valides distinctes (multimodalité) ?

Mesures : taux de réussite, longueur de trajectoire, efficacité d'échantillonnage (quantité de
données nécessaire pour atteindre un niveau de performance), généralisation, multimodalité.

## Structure du dépôt

```
.
├── ppo.py             # Agent PPO acteur-critique (PyTorch), actions continues gaussiennes
├── train.py           # Entraînement PPO sur D4RL Maze2D (récompense éparse)
├── test.py            # Évaluation d'un modèle entraîné (score normalisé D4RL, taux de réussite)
├── environment.yml    # Environnement conda (mti881)
├── setup_wsl.sh       # Installation complète dans WSL (paquets système, MuJoCo 2.1, conda)
├── PPO_logs/          # Journaux CSV d'entraînement (celui du modèle fourni est inclus)
├── PPO_preTrained/    # Poids sauvegardés ; contient le modèle PPO entraîné sur maze2d-umaze-v1
├── Proposition MTI881.pdf
└── MTI881_Projet_de_session_2026.pdf
```

## Installation (WSL + Miniconda)

D4RL Maze2D repose sur l'ancienne librairie `gym` et sur `mujoco-py` (lien Python vers le
simulateur MuJoCo 2.1). `mujoco-py` ne fonctionne pas sous Windows : on utilise donc **WSL**
(un Linux Ubuntu intégré à Windows), comme le dépôt de Diffuser.

1. **Installer WSL avec Ubuntu** (une seule fois, PowerShell en administrateur) :

   ```powershell
   wsl --install -d Ubuntu
   ```

2. **Installer Miniconda dans Ubuntu** (Miniconda installe Python et `conda`, un outil qui
   crée des environnements isolés, chacun avec ses propres versions de librairies) :

   ```bash
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh    # accepter, puis rouvrir le terminal
   ```

3. **Lancer le script d'installation** depuis la racine du dépôt, dans le terminal Ubuntu
   (le disque Windows est accessible sous `/mnt/c/...`) :

   ```bash
   cd /mnt/c/Users/<vous>/.../MTI881
   bash setup_wsl.sh
   ```

   Le script (il demande le mot de passe `sudo` au début) :
   - installe les paquets système nécessaires pour compiler `mujoco-py`
     (`build-essential`, `libosmesa6-dev`, `libgl1-mesa-dev`, `libglew-dev`, `libglfw3`, `patchelf`) ;
   - télécharge MuJoCo 2.1.0 dans `~/.mujoco/mujoco210` ;
   - crée l'environnement conda `mti881` à partir de `environment.yml` ;
   - ajoute `LD_LIBRARY_PATH=~/.mujoco/mujoco210/bin` à l'environnement (pour que `mujoco-py`
     trouve MuJoCo) ;
   - vérifie que `maze2d-umaze-v1` se charge. La première importation de `mujoco_py` compile
     une extension (environ 1 minute) ; les suivantes sont instantanées.

   Contenu de l'environnement `mti881` : **Python 3.9** (D4RL exige Python < 3.11), PyTorch
   (version CPU), `gym==0.23.1` (D4RL exige gym < 0.24), `numpy<1.24`, `cython<3`,
   `mujoco-py` 2.1 et D4RL (depuis GitHub). `dm_control` et `mujoco` (dépendances de D4RL)
   sont fixés à des versions qui s'installent sans compilation sous Python 3.9.

4. **Activer l'environnement** (à chaque nouveau terminal) :

   ```bash
   conda activate mti881
   ```

5. **Vérifier l'installation** :

   ```bash
   python -c "import gym, d4rl; print(gym.make('maze2d-umaze-v1').reset())"
   ```

6. **Mettre à jour** après une modification de `environment.yml` :

   ```bash
   conda env update -n mti881 -f environment.yml --prune
   ```

   (`--prune` retire les paquets qui ne sont plus listés.)

7. **Supprimer l'environnement** si besoin :

   ```bash
   conda deactivate
   conda env remove -n mti881
   ```

> **Affichage** : WSL sous Windows 10 n'a pas d'écran graphique intégré (WSLg existe seulement
> sous Windows 11). `test.py` a donc `render = False` par défaut. L'entraînement et l'évaluation
> n'ont pas besoin de rendu.

## Utilisation

```bash
python train.py   # entraîne PPO
python test.py    # évalue le modèle sauvegardé (score normalisé D4RL, taux de réussite)
```

- **Journaux** : `PPO_logs/<env_name>/` — fichiers CSV (épisode, pas de temps, récompense,
  taux de réussite). Chaque exécution crée un nouveau fichier.
- **Modèles** : `PPO_preTrained/<env_name>/PPO_<env_name>_<seed>_<run>.pth` — poids du réseau,
  sauvegardés tous les 100 000 pas. **Attention** : relancer `train.py` avec les mêmes valeurs
  écrase le modèle fourni ; changer `run_num_pretrained` pour le conserver.
- `test.py` affiche, pour chaque épisode, la récompense, le **score normalisé D4RL**
  (0 = politique aléatoire, 100 = expert ; la mesure rapportée dans l'article Diffuser) et la
  réussite, puis les moyennes.

Les hyperparamètres se modifient en haut de la fonction d'entraînement dans `train.py` :

| Paramètre | Rôle |
|---|---|
| `env_name` | Labyrinthe : `maze2d-umaze-v1`, `maze2d-medium-v1`, `maze2d-large-v1` |
| `max_ep_len` | Pas par épisode ; doit valoir la durée fixée par D4RL (300 / 600 / 800) |
| `max_training_timesteps` | Durée totale de l'entraînement (en pas) |
| `update_timestep`, `K_epochs` | Fréquence et nombre de passes des mises à jour PPO |
| `eps_clip` | Borne de « clipping » PPO (limite l'ampleur d'une mise à jour) |
| `gamma` | Facteur d'actualisation (poids des récompenses futures) |
| `lr_actor`, `lr_critic` | Taux d'apprentissage des deux réseaux |
| `action_std` et paramètres `*_decay_*` | Exploration : écart-type initial des actions et sa décroissance |

`test.py` doit utiliser le même `env_name` que l'entraînement pour retrouver le bon modèle.

L'entraînement s'arrête après `max_training_timesteps` pas (1 000 000 par défaut). Comme un
épisode Maze2D dure toujours `max_ep_len` pas, cela fait environ 3 334 épisodes (umaze),
1 667 (medium) ou 1 251 (large).

## Résultats — baseline PPO

Modèle fourni : `PPO_preTrained/maze2d-umaze-v1/PPO_maze2d-umaze-v1_0_0.pth`, entraîné avec les
hyperparamètres par défaut de `train.py` (1 000 200 pas, 3 334 épisodes, CPU). Journal :
`PPO_logs/maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_0.csv`.

Évaluation sur 100 épisodes (`test.py`) :

| Mesure | Valeur |
|---|---|
| Taux de réussite (but atteint au moins une fois) | 18 % |
| Récompense moyenne (sur ~300 possibles) | 49,1 |
| Score normalisé D4RL | 18,3 |

Pendant l'entraînement, le taux de réussite reste autour de 25–30 % du début à la fin, et le
score normalisé plafonne entre 20 et 41 dès 300 000 pas. Ce qui s'améliore : quand l'agent
atteint le but, il y arrive plus vite et y reste (≈ 273 / 300 de récompense par épisode réussi
en fin d'entraînement, contre ≈ 152 au début). Interprétation : PPO apprend à rejoindre le but
depuis les départs proches, mais, avec une récompense éparse, ne trouve jamais de signal depuis
les départs éloignés. C'est précisément la difficulté que Diffuser vise à contourner.

Pistes pour une baseline plus forte : entraîner sur `maze2d-umaze-dense-v1` (récompense selon
la distance) et évaluer sur la version éparse, ajouter GAE à `ppo.py`, garder plus
d'exploration (`action_std`), ou essayer SAC.

### Origine de l'implémentation PPO

`ppo.py`, `train.py` et `test.py` proviennent du dépôt
[nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch) (Nikhil Barhate).
Nous les avons adaptés à D4RL Maze2D : remplacement de Roboschool par `d4rl`, ajout de la
position du but à l'observation, actions bornées à `[-1, 1]`, suivi du taux de réussite et du
score normalisé D4RL.

## Formulation du problème (MDP)

- **Environnement** : D4RL Maze2D. Une masse ponctuelle se déplace dans un labyrinthe 2D ; le
  but est fixe pour chaque labyrinthe et la position de départ est tirée au hasard.
- **État** (6 dimensions) : position et vitesse de l'agent `[x, y, vx, vy]` (l'observation
  D4RL) concaténées à la position du but `[gx, gy]`.
- **Action** (2 dimensions, continue) : force appliquée en x et y, dans `[-1, 1]`.
- **Récompense** : éparse — 1 à chaque pas où l'agent est à moins de 0,5 du but, 0 sinon.
  Aucune pénalité de déplacement.
- **Fin d'épisode** : l'épisode ne s'arrête pas au but ; il dure toujours 300 / 600 / 800 pas
  (umaze / medium / large). Plus l'agent arrive vite et reste au but, plus la récompense totale
  est élevée. Un épisode est une **réussite** si l'agent a atteint le but au moins une fois.
- **Variante Multi2D (à venir)** : plusieurs points intermédiaires à visiter ; un bonus pour
  chaque nouvel objectif visité et pour le but final.

## Feuille de route

| Semaines | Étape | Résultat attendu |
|---|---|---|
| 1 | Prototype | Agent RL classique entraîné (baseline fonctionnelle + jeu de trajectoires) |
| 2–5 | Prototype (suite) | Diffuser entraîné, trajectoires valides sur objectif unique puis multi-objectifs |
| 6–7 | Expérimentation | Comparaisons : efficacité d'échantillonnage, généralisation, multimodalité |
| 8–9 | Analyse | Interprétation des résultats, limites |
| 10–11 | Finalité | Rapport final et présentation orale |

Données pour Diffuser : jeux de données Maze2D de D4RL (`env.get_dataset()`) et, au besoin, trajectoires
générées par l'agent RL entraîné.

## Références

1. Janner, M., Du, Y., Tenenbaum, J. B., & Levine, S. (2022). *Planning with Diffusion for
   Flexible Behavior Synthesis*. <https://arxiv.org/abs/2205.09991>
2. Ajay, A., Du, Y., Gupta, A., Tenenbaum, J., Jaakkola, T., & Agrawal, P. (2022). *Is
   Conditional Generative Modeling all you need for Decision-Making?*
   <https://arxiv.org/abs/2211.15657>
3. Fu, J., Kumar, A., Nachum, O., Tucker, G., & Levine, S. (2021). *D4RL: Datasets for Deep
   Data-Driven Reinforcement Learning*. <https://arxiv.org/abs/2004.07219>
4. D4RL — liste des tâches (Maze2D). <https://github.com/Farama-Foundation/d4rl/wiki/Tasks>
5. Dépôt Diffuser : <https://github.com/jannerm/diffuser>
6. Barhate, N. (2021). *Minimal PyTorch Implementation of Proximal Policy Optimization*.
   <https://github.com/nikhilbarhate99/PPO-PyTorch>
