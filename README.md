# Planification par diffusion versus apprentissage par renforcement classique

Projet de session MTI881 (ÉTS, automne 2026) — Antoine Godin et Olivier Laroche.

Ce projet compare deux façons de faire naviguer un agent dans un labyrinthe 2D où la
récompense est rare (on ne reçoit un signal qu'en atteignant le but) :

- **Diffuser** (Janner et al., 2022) : un modèle de diffusion apprend la distribution de
  *trajectoires entières*, puis génère un plan par débruitage, conditionné sur l'état de départ
  et le but (comme de l'« inpainting » d'image).
- **Un agent RL classique** (baseline, PPO pour l'instant) : apprend une politique pas à pas
  à partir des récompenses observées.

Environnement : Maze2D (PointMaze de Gymnasium-Robotics, simulé avec MuJoCo), puis une
variante multi-objectifs (Multi2D) où l'agent doit passer par plusieurs points avant le but final.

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
├── train.py           # Entraînement PPO sur PointMaze (récompense éparse)
├── test.py            # Évaluation d'un modèle entraîné, avec rendu visuel
├── environment.yml    # Environnement conda (mti881)
├── PPO_logs/          # Journaux CSV d'entraînement (créé à l'exécution)
├── PPO_preTrained/    # Poids sauvegardés (créé à l'exécution)
├── Proposition MTI881.pdf
└── MTI881_Projet_de_session_2026.pdf
```

## Installation avec Miniconda

Miniconda est une version légère d'Anaconda : elle installe Python et `conda`, un outil qui
crée des environnements isolés (chaque projet a ses propres versions de librairies).

1. **Installer Miniconda** : suivre les instructions sur
   <https://docs.anaconda.com/miniconda/>. Sous Windows, utiliser ensuite
   « Anaconda Prompt » (ou un terminal où `conda` est disponible).

2. **Créer l'environnement** (depuis la racine du dépôt) :

   ```bash
   conda env create -f environment.yml
   ```

   Cela crée l'environnement `mti881` avec **Python 3.11** et les dépendances principales :
   - PyTorch (réseaux de neurones)
   - Gymnasium >= 1.0 (interface standard des environnements RL)
   - Gymnasium-Robotics (labyrinthes PointMaze)
   - MuJoCo (moteur de simulation physique)
   - Stable-Baselines3 (implémentations RL de référence pour la baseline)
   - Minari (jeux de données hors ligne, successeur de D4RL, pour entraîner Diffuser)

3. **Activer l'environnement** (à chaque nouvelle session de terminal) :

   ```bash
   conda activate mti881
   ```

4. **Vérifier l'installation** :

   ```bash
   python -c "import gymnasium as gym, gymnasium_robotics; gym.register_envs(gymnasium_robotics); gym.make('PointMaze_UMaze-v3')"
   ```

   Aucune erreur = l'environnement fonctionne.

5. **Mettre à jour** après une modification de `environment.yml` :

   ```bash
   conda env update -f environment.yml --prune
   ```

   (`--prune` retire les paquets qui ne sont plus listés.)

6. **Supprimer l'environnement** si besoin :

   ```bash
   conda deactivate
   conda env remove -n mti881
   ```

> **Note Windows** : le rendu visuel de MuJoCo (`render_mode="human"`, utilisé par `test.py`)
> nécessite un pilote graphique OpenGL fonctionnel. Si la fenêtre ne s'ouvre pas, mettre à jour
> le pilote de la carte graphique. L'entraînement, lui, n'a pas besoin de rendu.

## Utilisation

```bash
python train.py   # entraîne PPO
python test.py    # charge le modèle et affiche l'agent dans le labyrinthe
```

- **Journaux** : `PPO_logs/<env_name>/` — fichiers CSV (épisode, pas de temps, récompense,
  taux de réussite). Chaque exécution crée un nouveau fichier.
- **Modèles** : `PPO_preTrained/<env_name>/` — poids du réseau sauvegardés périodiquement.
- `test.py` affiche la récompense et le taux de réussite de chaque épisode.

Les hyperparamètres se modifient en haut de la fonction d'entraînement dans `train.py` :

| Paramètre | Rôle |
|---|---|
| `env_name` | Labyrinthe : `PointMaze_UMaze-v3`, `PointMaze_Medium-v3`, `PointMaze_Large-v3` |
| `max_ep_len` | Nombre maximal de pas par épisode |
| `max_training_timesteps` | Durée totale de l'entraînement (en pas) |
| `update_timestep`, `K_epochs` | Fréquence et nombre de passes des mises à jour PPO |
| `eps_clip` | Borne de « clipping » PPO (limite l'ampleur d'une mise à jour) |
| `gamma` | Facteur d'actualisation (poids des récompenses futures) |
| `lr_actor`, `lr_critic` | Taux d'apprentissage des deux réseaux |
| `action_std` et paramètres `*_decay_*` | Exploration : écart-type initial des actions et sa décroissance |

`test.py` doit utiliser le même `env_name` que l'entraînement pour retrouver le bon modèle.

### Origine de l'implémentation PPO

`ppo.py`, `train.py` et `test.py` proviennent du dépôt
[nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch) (Nikhil Barhate).
Nous les avons adaptés à PointMaze : passage de `gym`/Roboschool à Gymnasium, observation
(un dictionnaire) aplatie en vecteur, actions bornées à `[-1, 1]` et suivi du taux de réussite.

## Formulation du problème (MDP)

- **Environnement** : PointMaze (Gymnasium-Robotics). Une bille se déplace dans un labyrinthe 2D.
  `continuing_task=False` : l'épisode se termine dès que le but est atteint.
- **État** (6 dimensions) : position et vitesse de l'agent `[x, y, vx, vy]` concaténées à la
  position du but `[gx, gy]`.
- **Action** (2 dimensions, continue) : force appliquée en x et y, dans `[-1, 1]`.
- **Récompense** : éparse — 1 lorsque l'agent atteint le but, 0 sinon. Aucune pénalité de
  déplacement.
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

Données pour Diffuser : jeux de données Maze2D de D4RL (via Minari) et, au besoin, trajectoires
générées par l'agent RL entraîné.

## Références

1. Janner, M., Du, Y., Tenenbaum, J. B., & Levine, S. (2022). *Planning with Diffusion for
   Flexible Behavior Synthesis*. <https://arxiv.org/abs/2205.09991>
2. Ajay, A., Du, Y., Gupta, A., Tenenbaum, J., Jaakkola, T., & Agrawal, P. (2022). *Is
   Conditional Generative Modeling all you need for Decision-Making?*
   <https://arxiv.org/abs/2211.15657>
3. Fu, J., Kumar, A., Nachum, O., Tucker, G., & Levine, S. (2021). *D4RL: Datasets for Deep
   Data-Driven Reinforcement Learning*. <https://arxiv.org/abs/2004.07219>
4. Gymnasium-Robotics — PointMaze. <https://robotics.farama.org/envs/maze/point_maze/>
5. Dépôt Diffuser : <https://github.com/jannerm/diffuser>
6. Barhate, N. (2021). *Minimal PyTorch Implementation of Proximal Policy Optimization*.
   <https://github.com/nikhilbarhate99/PPO-PyTorch>
