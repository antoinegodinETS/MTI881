# Planification par diffusion versus apprentissage par renforcement classique

Projet de session MTI881 (ÉTS, automne 2026) — Antoine Godin et Olivier Laroche.
Comparaison de Diffuser (planification par diffusion) et d'une baseline PPO sur le labyrinthe
D4RL Maze2D, à récompense éparse (état : position, vitesse et but ; action : force 2D ; récompense 1 au but).

Résultats, analyse et limites : [`documentation/resultats.md`](documentation/resultats.md).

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
- `test.py --seed N` : fixe les positions de départ (les mêmes que `test_diffuser.py --seed N`) et écrit le détail
  par épisode dans `PPO_logs/<env>/eval_PPO_1_0_seed<N>.csv` (ou `--out`). Sans `--seed`, rien n'est fixé ni écrit.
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
  64 pas de diffusion ; medium : 256 et 256 ; large : 384 et 256). L'entraînement d'origine compte 2 000 000 de
  pas : environ 10 jours sur CPU pour umaze (~2,4 pas/s mesurés), d'où la valeur par défaut plus courte de `--steps`.
- Poids dans `Diffuser_preTrained/<env>/diffusion/H<horizon>_T<diffusion>/state_<N>.pt` (~30 Mo chacun ;
  seul le dernier de chaque labyrinthe est versionné) ; `--logbase <dossier>` les place ailleurs, et les deux scripts doivent recevoir le même.
  La première exécution télécharge le jeu de données D4RL (35 Mo pour umaze) dans `~/.d4rl/datasets`,
  ou dans `D4RL_DATASET_DIR` si cette variable est définie.
- `state_<N>.pt` est réécrit tous les 1000 pas jusqu'à la prochaine étiquette : le pas réel est affiché à
  l'évaluation. Pendant l'entraînement, n'évaluer que les étiquettes qui ont déjà une suivante.
- **Attention** : relancer `train_diffuser.py` avec le même `--logbase` écrase les poids existants.

### Entraînement sur GPU

Testé sur une RTX 2060 (6 Go) : ~21 pas/s sur umaze, ~17 sur medium, ~13 sur large, moins de 1,2 Go de mémoire vidéo.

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
  Repère CPU : `t: 42`. Si la ligne indique `device : cpu`, ne pas lancer l'étape 5.
- **Mémoire vidéo** : une RTX 2060 a 6 Go ou 12 Go selon le modèle. La mesure se termine par
  `gpu memory : peak X GB of Y GB`, le pic réservé par PyTorch et la mémoire de la carte. Vérifier que X reste
  bien sous Y avant de lancer l'étape 5 (environ 1 à 1,2 Go selon le labyrinthe).
- **Poids** : `Diffuser_preTrained/maze2d-umaze-v1/diffusion/H128_T64/state_<N>.pt`, avec `N` = 0, 20000,
  40000, etc. `--epoch 20000` n'est complet qu'une fois `state_40000.pt` créé. Pour évaluer sur une autre
  machine, copier tout le dossier `H128_T64/` (les `.pkl` et le `.pt`), puis passer `--logbase` : un modèle
  entraîné sur GPU se charge aussi sur CPU.
- **Reprise : non prise en charge.** Le code d'origine n'enregistre pas l'état de l'optimiseur et repart
  toujours du pas 0. Après une interruption, les poids déjà écrits restent évaluables, mais il faut
  recommencer l'entraînement, avec un autre `--logbase` pour ne pas les écraser. Empêcher la mise en veille
  de Windows pendant l'entraînement : elle interrompt WSL.

### Medium et large : mémoire du jeu de données

Le code d'origine réserve `max_n_episodes × max_path_length` lignes par champ pour le jeu de données, trop pour
8 Go de RAM. Ces options la réduisent sans perte de données (elles restent au-dessus du plus long segment et du
nombre d'épisodes de chaque jeu, voir [résultats](documentation/resultats.md#détails-des-entraînements)) :

```bash
python -u script/train_diffuser.py --env maze2d-medium-v1 --steps 500000 --saves 25 --max_path_length 13056 \
    > Diffuser_logs/maze2d-medium-v1/train_gpu.log 2>&1
python -u script/train_diffuser.py --env maze2d-large-v1 --steps 500000 --saves 25 --max_path_length 30496 \
    --max_n_episodes 1100 > Diffuser_logs/maze2d-large-v1/train_gpu.log 2>&1

python script/test_diffuser.py --env maze2d-medium-v1 --episodes 100   # dernier poids ; --epoch N pour un autre
python script/test_diffuser.py --env maze2d-large-v1 --episodes 100
```

### Figures des plans

```bash
python script/plot_diffuser_plans.py [--seed 1] [--out figures]   # ~1 min sur CPU, avec le dernier poids d'umaze
```

Écrit quatre PNG sur le plan du labyrinthe, avec le pas réel et la seed dans le titre et le nom de fichier ;
trois sont versionnés dans `figures/` :

- `plan_vs_executed_*` : plan et trajet réellement exécuté depuis quatre cellules, dont (3, 1) ;
- `plan_samples_start*` : 12 plans tirés avec le même départ et le même but, sans sélection ; le titre mesure leur écart ;
- `denoising_start*` : un même plan, du bruit (t = 64) au plan final (t = 0).

## Évaluation sur plusieurs seeds

`eval_multiseed.py` évalue les poids fournis de Diffuser et de PPO sur plusieurs seeds (positions de départ),
sans réentraîner, puis agrège les résultats. Sur le PC à GPU :

```bash
conda activate mti881-gpu
cd ~/MTI881 && git pull
python script/eval_multiseed.py   # Diffuser et PPO, umaze, medium et large, seeds 1 à 5, 100 épisodes chacune
```

- Options : `--methods diffuser ppo`, `--mazes umaze medium large`, `--seeds 1 2 3 4 5`, `--episodes 100`,
  `--diffuser-epoch umaze=1980000 medium=480000 large=480000` (étiquette `N` de `state_N.pt`, par défaut les poids
  versionnés), `--out-root` (dossier des sorties, par défaut le dépôt), `--summary`.
- Utilise CUDA si disponible, sinon le CPU. Une évaluation déjà faite (son CSV existe) est sautée : relancer la même
  commande reprend après une interruption. Un CSV avec un autre nombre d'épisodes arrête le script.
- Sorties :
  - `Diffuser_logs/<env>/eval_step<pas réel>_seed<N>.csv` (les fichiers `_seed1` existants sont réutilisés) ;
  - `PPO_logs/<env>/eval_PPO_1_0_seed<N>.csv` ;
  - `multiseed_summary.csv` : par méthode et labyrinthe, réussite, atteinte et score normalisé en moyenne ±
    écart-type entre seeds, et moyenne des erreurs-types par seed (`score_se_mean`) ; le même tableau est affiché.

## Graphes d'entraînement (TensorBoard)

Les entraînements n'écrivent pas de données TensorBoard : `logs_to_tensorboard.py` convertit après coup les
journaux versionnés, avec une exécution par entraînement.

```bash
conda env update -n mti881 -f environment.yml --prune   # environnement déjà installé : ajoute tensorboard
python script/logs_to_tensorboard.py [--out tensorboard_logs]
tensorboard --logdir tensorboard_logs --samples_per_plugin scalars=25000   # http://localhost:6006
```

- Sans `--samples_per_plugin`, TensorBoard n'affiche qu'un échantillon de 1000 points par courbe.
- Lire l'axe **STEP**, le pas réel d'entraînement, et mettre le lissage à 0 pour voir les valeurs brutes.
- Une exécution par entraînement GPU de Diffuser (`diffuser_<labyrinthe>_gpu_seed1`) et par journal PPO ; les
  évaluations sont trouvées d'après les fichiers `Diffuser_logs/<env>/eval_step<pas>_seed<seed>.csv`.
- Signification de chaque courbe : [résultats](documentation/resultats.md#graphes-tensorboard--signification-des-étiquettes).

## Structure

```
script/          # ppo.py (agent PPO), train.py, test.py, record.py ; train_diffuser.py, test_diffuser.py ;
                 # eval_multiseed.py (plusieurs seeds), plot_diffuser_plans.py (figures des plans),
                 # logs_to_tensorboard.py (graphes)
third_party/     # code réutilisé : diffuser/ (voir UPSTREAM.md)
video/           # PPO_<env>.gif : l'agent entraîné en action, un GIF par labyrinthe
figures/         # plans de Diffuser sur le labyrinthe (PNG)
documentation/   # résultats et analyse (resultats.md), énoncé du projet et proposition (PDF)
PPO_logs/  PPO_preTrained/   # journaux et modèles entraînés fournis
Diffuser_logs/   # journaux et évaluations de Diffuser ; Diffuser_preTrained/ (poids, seul le dernier de chaque labyrinthe est versionné)
setup_wsl.sh     # installation dans WSL
environment.yml  # environnement conda mti881 ; environment-gpu.yml : variante CUDA mti881-gpu
```

## Dépannage

- `conda` introuvable : rouvrir le terminal Ubuntu après l'installation de Miniconda.
- « GLEW initalization error » : il faut `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so`
  (déjà défini par `setup_wsl.sh` ; relancer `conda activate mti881`).
- Aucune fenêtre : `echo $DISPLAY` doit afficher `:0` ; sinon utiliser `test.py --no_render` et `record.py`.
- Mémoire insuffisante à l'entraînement de medium ou large : voir
  [Medium et large : mémoire du jeu de données](#medium-et-large--mémoire-du-jeu-de-données).
- TensorBoard affiche encore `diffuser_umaze_cpu_seed1` : dossier d'une ancienne version du convertisseur,
  à supprimer de `tensorboard_logs/`.

## Crédits et références

Le code PPO est adapté de [nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch).
Le code de Diffuser est repris tel quel dans `third_party/diffuser/` (licence MIT), avec de petites
modifications listées dans [`UPSTREAM.md`](third_party/diffuser/UPSTREAM.md).

- Diffuser (article) : <https://arxiv.org/abs/2205.09991>
- Diffuser (dépôt) : <https://github.com/jannerm/diffuser>
- Tâches D4RL : <https://github.com/Farama-Foundation/d4rl/wiki/Tasks>
- PPO-PyTorch : <https://github.com/nikhilbarhate99/PPO-PyTorch>
