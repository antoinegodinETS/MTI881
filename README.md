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

## Diffuser

Diffuser n'est pas réimplémenté : le code vient du dépôt d'origine (branche `maze2d`) et se trouve dans
`third_party/diffuser/`. [`UPSTREAM.md`](third_party/diffuser/UPSTREAM.md) donne le commit, la licence (MIT)
et la liste exacte des modifications. L'entraînement et l'évaluation passent par deux scripts de l'équipe :

```bash
python script/train_diffuser.py --env <env> [--steps 50000] [--saves 10]   # entraîne Diffuser
python script/test_diffuser.py --env <env> [--episodes 10] [--epoch N]     # planifie et évalue dans l'environnement
```

- `test_diffuser.py` planifie une fois par épisode, puis suit le plan dans le vrai environnement avec le
  contrôleur de Diffuser. Il affiche le taux de réussite et le score normalisé D4RL, mesurés comme dans
  `test.py` (au but au dernier pas), et écrit le détail dans `Diffuser_logs/<env>/`.
- Les hyperparamètres sont ceux de `third_party/diffuser/config/maze2d.py` (umaze : horizon 128,
  64 pas de diffusion). L'entraînement d'origine compte 2 000 000 de pas : compter ~13 jours sur CPU
  (1,7 pas/s sur 4 cœurs), d'où la valeur par défaut plus courte de `--steps`.
- Poids dans `Diffuser_preTrained/<env>/diffusion/H<horizon>_T<diffusion>/state_<N>.pt` (~30 Mo chacun ;
  seul le dernier de chaque labyrinthe est versionné) ; `--logbase <dossier>` les place ailleurs, et les deux scripts doivent recevoir le même.
  La première exécution télécharge le jeu de données D4RL (35 Mo pour umaze) dans `~/.d4rl/datasets`,
  ou dans `D4RL_DATASET_DIR` si cette variable est définie.
- `state_<N>.pt` est réécrit tous les 1000 pas jusqu'à la prochaine étiquette : le pas réel est affiché à
  l'évaluation. Pendant l'entraînement, n'évaluer que les étiquettes qui ont déjà une suivante.
- **Attention** : relancer `train_diffuser.py` avec le même `--logbase` écrase les poids existants.

### Entraînement sur GPU

**Cette section a été rédigée sans GPU** : aucune de ces commandes n'avait été exécutée sur une carte au moment de l'écrire.
Seules des vérifications indirectes ont été faites : `environment-gpu.yml` s'installe de zéro, l'entraînement
et l'évaluation y tournent sans GPU (repli sur le CPU), ce `torch` (2.8.0+cu129) est compilé pour `sm_75`,
l'architecture de la RTX 2060, et le code a été relu pour un périphérique CUDA. Le débit, la mémoire utilisée
et l'entraînement sur une vraie carte restent à mesurer.

```bash
# 1. Dans Ubuntu (WSL). Sous Windows, installer un pilote NVIDIA récent pour la RTX 2060 ;
#    ne pas installer de pilote ni CUDA dans Ubuntu. Cette commande doit lister la carte :
nvidia-smi

# 2. Installation, avec Miniconda déjà installé dans Ubuntu (voir Installation)
git clone --branch fm/mti881-diffuser-umaze https://github.com/Larolivier/MTI881.git
cd MTI881
bash setup_wsl.sh environment-gpu.yml
conda activate mti881-gpu    # à chaque nouveau terminal

# 3. Vérification : doit afficher True, puis le nom de la carte
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Mesure du débit (~1 min sur GPU)
python -u script/train_diffuser.py --steps 1000 --saves 1 --logbase /tmp/diffuser_debit | grep -E '^device|^gpu memory|^[0-9]+: '

# 5. Entraînement complet, un poids tous les 20 000 pas (~3 Go au total)
mkdir -p Diffuser_logs/maze2d-umaze-v1
nohup python -u script/train_diffuser.py --steps 2000000 --saves 100 \
    > Diffuser_logs/maze2d-umaze-v1/train_gpu.log 2>&1 &
tail -f Diffuser_logs/maze2d-umaze-v1/train_gpu.log | grep -E '^[0-9]+: '   # Ctrl+C n'arrête que l'affichage

# 6. Évaluation d'un poids, sans attendre la fin (ici le premier, sur CPU pour laisser le GPU à l'entraînement)
CUDA_VISIBLE_DEVICES= python script/test_diffuser.py --epoch 20000 --episodes 100
```

- **Débit** : la mesure doit afficher `device : cuda`. Chaque ligne se termine par `t:`, la durée de 100 pas
  en secondes (ignorer la première) : le débit vaut `100 / t` pas/s et la durée totale `2 000 000 / débit`.
  Repère CPU : `t: 58`. Si la ligne indique `device : cpu`, ne pas lancer l'étape 5.
- **Mémoire vidéo** : une RTX 2060 a 6 Go ou 12 Go selon le modèle. La mesure se termine par
  `gpu memory : peak X GB of Y GB`, le pic réservé par PyTorch et la mémoire de la carte. Vérifier que X reste
  bien sous Y avant de lancer l'étape 5 ; ce pic n'a pas encore été mesuré sur une vraie carte.
- **Poids** : `Diffuser_preTrained/maze2d-umaze-v1/diffusion/H128_T64/state_<N>.pt`, avec `N` = 0, 20000,
  40000, etc. `--epoch 20000` n'est complet qu'une fois `state_40000.pt` créé. Pour évaluer sur une autre
  machine, copier tout le dossier `H128_T64/` (les `.pkl` et le `.pt`), puis passer `--logbase` : un modèle
  entraîné sur GPU se charge aussi sur CPU.
- **Reprise : non prise en charge.** Le code d'origine n'enregistre pas l'état de l'optimiseur et repart
  toujours du pas 0. Après une interruption, les poids déjà écrits restent évaluables, mais il faut
  recommencer l'entraînement, avec un autre `--logbase` pour ne pas les écraser. Empêcher la mise en veille
  de Windows pendant l'entraînement : elle interrompt WSL.

### Figures des plans

```bash
python script/plot_diffuser_plans.py [--seed 1] [--out figures]   # ~1 min sur CPU, avec le dernier poids d'umaze
```

Écrit quatre PNG sur le plan du labyrinthe, avec le pas réel et la seed dans le titre et le nom de fichier ;
trois sont versionnés dans `figures/` :

- `plan_vs_executed_*` : plan et trajet réellement exécuté depuis quatre cellules, dont (3, 1) ;
- `plan_samples_start*` : 12 plans tirés avec le même départ et le même but, sans sélection ; le titre mesure leur écart ;
- `denoising_start*` : un même plan, du bruit (t = 64) au plan final (t = 0).

Depuis (3, 1), les 12 plans suivent le même couloir, à 0,06 case en moyenne du plan moyen ; 3 coupent le coin du
mur central. Ces figures ne montrent pas de multimodalité et ne permettent pas d'en conclure : umaze n'a qu'un
seul chemin vers le but. Il faudrait une expérience dédiée, sur un labyrinthe à plusieurs chemins.

## Graphes d'entraînement (TensorBoard)

Les entraînements n'écrivent pas de données TensorBoard : `logs_to_tensorboard.py` convertit après coup les
journaux versionnés, avec une exécution par entraînement.

```bash
conda env update -n mti881 -f environment.yml --prune   # environnement déjà installé : ajoute tensorboard
python script/logs_to_tensorboard.py [--out tensorboard_logs]
tensorboard --logdir tensorboard_logs --samples_per_plugin scalars=25000   # http://localhost:6006
```

- Sans `--samples_per_plugin`, TensorBoard n'affiche qu'un échantillon de 1000 points par courbe.
- Lire l'axe **STEP**, le pas réel d'entraînement : les journaux n'ont pas d'horodatage, donc les axes de temps
  n'ont aucun sens. Mettre le lissage à 0 pour voir les valeurs brutes.
- `train/logged_loss_last_batch_div_by_2` et `train/a0_loss_last_batch` : valeurs du journal tous les 100 pas,
  sur le dernier lot seulement. La première est divisée par `gradient_accumulate_every` (2), pas la seconde.
- `timing/seconds_per_100_steps_excl_stalls_and_epoch_starts` : **les arrêts sont exclus**. Sont retirés les
  intervalles de plus de 10 fois la médiane (5,75 h et 1 h sur GPU, 624 s sur CPU) et la première ligne de chaque
  époque, où le minuteur vient de repartir (~1 pas mesuré, et même -0,82 s au pas 1 470 000).
- `eval_100ep/*` et `eval_30ep/*` : évaluations placées au pas réel du poids, pas à son étiquette
  (`label=5000` = pas 9000). Elles restent séparées, car 30 épisodes sont trop peu : 100 % contre 94 % au pas 9000.
  Le pas 0 provient d'un poids non entraîné à part. Le suivi est très clairsemé : 3 points sur CPU, 1 seul sur GPU.
- `train_ppo/*` : moyennes des quelques épisodes de chaque intervalle du journal, bruit d'exploration compris.
  Récompense brute, à ne pas comparer aux scores normalisés de Diffuser. `ppo_umaze_log_0_old_params` est
  l'ancien entraînement d'umaze, avant le réglage des hyperparamètres.

## Structure

```
script/          # ppo.py (agent PPO), train.py, test.py, record.py ; train_diffuser.py, test_diffuser.py ;
                 # plot_diffuser_plans.py (figures des plans), logs_to_tensorboard.py (graphes)
third_party/     # code réutilisé : diffuser/ (voir UPSTREAM.md)
video/           # PPO_<env>.gif : l'agent entraîné en action, un GIF par labyrinthe
figures/         # plans de Diffuser sur le labyrinthe (PNG)
documentation/   # énoncé du projet et proposition (PDF)
PPO_logs/  PPO_preTrained/   # journaux et modèles entraînés fournis
Diffuser_logs/   # évaluations de Diffuser ; Diffuser_preTrained/ (poids, seul le dernier d'umaze est versionné)
setup_wsl.sh     # installation dans WSL
environment.yml  # environnement conda mti881 ; environment-gpu.yml : variante CUDA mti881-gpu
```

## Dépannage

- `conda` introuvable : rouvrir le terminal Ubuntu après l'installation de Miniconda.
- « GLEW initalization error » : il faut `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so`
  (déjà défini par `setup_wsl.sh` ; relancer `conda activate mti881`).
- Aucune fenêtre : `echo $DISPLAY` doit afficher `:0` ; sinon utiliser `test.py --no_render` et `record.py`.

## Résultats actuels

### PPO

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

### Diffuser

Modèle `maze2d-umaze-v1` entraîné sur CPU (seed 1, paramètres d'origine). L'entraînement lancé avec
`python script/train_diffuser.py --steps 50000 --saves 10` a été arrêté volontairement à 34 400 pas, soit
moins de 2 % des 2 M de pas d'origine ; le dernier poids complet date du pas 34 000. Évaluation sur
100 épisodes (`test_diffuser.py --seed 1`, mêmes positions de départ), réussite mesurée comme pour PPO :

| Pas d'entraînement | Réussite (au but au dernier pas) | Score normalisé D4RL (± erreur-type) |
|---|---|---|
| 0 (non entraîné) | 26 % | -0,5 |
| 9 000 | 94 % | 112,5 ± 4,0 |
| **34 000** | **100 %** | **108,8 ± 4,4** |

Référence de l'article : 113,9 ± 3,1.

- **Non entraîné** : le contrôleur va droit vers le but, d'où des réussites seulement depuis la cellule du but et sa voisine.
- **Pas 9 000** : les 6 échecs viennent tous de la cellule la plus éloignée, (3, 1), à 8 réussites sur 14.
- **Pas 34 000** : (3, 1) passe à 14 sur 14, mais de justesse. L'agent y reste en moyenne 37 pas au but,
  contre 179 à 218 pas depuis les autres cellules, et il arrive au plus tard vers le pas 293 sur 300.
  Le score plus bas qu'au pas 9 000 reste dans l'erreur-type.
- Ces résultats ne servent pas encore à comparer Diffuser et PPO : entraînement court, une seule seed.
  Les poids de cet entraînement sur CPU ne sont pas versionnés ; détails par épisode et journal d'entraînement dans
  `Diffuser_logs/maze2d-umaze-v1/`. `eval_30ep_summary.log` (30 épisodes par poids) est trop court pour
  conclure : il donnait 100 % au pas 9 000.

Un entraînement complet de `maze2d-umaze-v1` a ensuite été réalisé sur une RTX 2060 (2 000 000 de pas, seed 1,
~21 pas/s, ~26 h de calcul, pic de 1,02 Go de mémoire vidéo ; journal : `Diffuser_logs/maze2d-umaze-v1/train_gpu.log`).
L'exécution s'est aussi figée deux fois, environ 5,75 h puis 1 h, sans effet visible sur la perte.
Son dernier poids est versionné dans `Diffuser_preTrained/maze2d-umaze-v1/diffusion/H128_T64/`, avec les
fichiers de configuration nécessaires à son chargement. `state_1980000.pt` a été écrit au pas réel 1 999 000.
Évaluation sur 100 épisodes (`python script/test_diffuser.py --episodes 100`, seed 1) :

| Modèle | Pas d'entraînement | Réussite (au but au dernier pas) | Score normalisé D4RL (± erreur-type) |
|---|---|---|---|
| CPU | 34 000 | 100 % | 108,8 ± 4,4 |
| **GPU** | **1 999 000** | **99 %** | **110,7 ± 4,1** |

Le seul échec du modèle GPU part de la cellule la plus éloignée, (3, 1).
**Conclusion : sur umaze, les ~2 M de pas n'apportent aucune différence mesurable par rapport aux 34 000 pas**
(une seule seed, 100 épisodes : un épisode d'écart et des scores dans l'erreur-type). Détail par épisode :
`Diffuser_logs/maze2d-umaze-v1/eval_step1999000_seed1.csv`.

`maze2d-medium-v1` et `maze2d-large-v1` ont ensuite été entraînés sur la même carte, 500 000 pas chacun
(le quart des 2 M de l'article), seed 1, un poids tous les 20 000 pas. Avec 8 Go de RAM, il faut réduire
la mémoire réservée au jeu de données, sans perte de données (segment le plus long : 13 024 pas pour
medium, 30 470 pour large ; large compte 1 062 épisodes) :

```bash
python -u script/train_diffuser.py --env maze2d-medium-v1 --steps 500000 --saves 25 --max_path_length 13056
python -u script/train_diffuser.py --env maze2d-large-v1 --steps 500000 --saves 25 --max_path_length 30496 --max_n_episodes 1100
```

- medium : ~17 pas/s, pic de 1,08 Go de mémoire vidéo ; large : ~14 pas/s, pic de 1,14 Go.
- Journaux dans `Diffuser_logs/<env>/train_gpu.log`. L'entraînement de large a été lancé par un script
  temporaire équivalent à `--max_n_episodes 1100`, ajouté ensuite à `train_diffuser.py`.
- Le dernier poids de chacun (`state_480000.pt`, pas réel 499 000) est versionné avec ses fichiers de
  configuration. Ils n'ont pas encore été évalués :

```bash
python script/test_diffuser.py --env maze2d-medium-v1 --episodes 100
python script/test_diffuser.py --env maze2d-large-v1 --episodes 100
```

## Crédits et références

Le code PPO est adapté de [nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch).
Le code de Diffuser est repris tel quel dans `third_party/diffuser/` (licence MIT), avec de petites
modifications listées dans [`UPSTREAM.md`](third_party/diffuser/UPSTREAM.md).

- Diffuser (article) : <https://arxiv.org/abs/2205.09991>
- Diffuser (dépôt) : <https://github.com/jannerm/diffuser>
- Tâches D4RL : <https://github.com/Farama-Foundation/d4rl/wiki/Tasks>
- PPO-PyTorch : <https://github.com/nikhilbarhate99/PPO-PyTorch>
