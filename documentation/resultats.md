# Résultats et analyse

Résultats du projet MTI881 : baseline PPO et Diffuser sur D4RL Maze2D (`maze2d-umaze-v1`, `maze2d-medium-v1`,
`maze2d-large-v1`). L'installation et les commandes sont dans le [README](../README.md).

Conventions utilisées partout :

- **Réussite** : l'agent est au but au **dernier pas** de l'épisode (pas seulement passé par le but).
  « Atteint » (`reached`) : il a touché le but au moins une fois.
- **Score normalisé D4RL** : 0 = politique aléatoire, 100 = contrôleur « expert » de D4RL (non optimal, d'où
  des scores supérieurs à 100). La récompense vaut 1 par pas passé au but : le score mesure donc surtout
  **combien de temps** l'agent reste au but, voir [Pourquoi mener avec le taux de réussite](#pourquoi-mener-avec-le-taux-de-réussite).
- **± erreur-type** : écart-type des scores par épisode divisé par √(nombre d'épisodes).
- **Pas réel** : pas d'entraînement auquel le poids a été écrit, affiché par `test_diffuser.py`. Il diffère de
  l'étiquette du fichier `state_<N>.pt` (voir [Limites connues](#limites-connues)).
- Toutes les évaluations de Diffuser portent sur 100 épisodes avec `--seed 1` : mêmes positions de départ d'un
  modèle à l'autre pour un labyrinthe donné.

## PPO

Modèles fournis (`PPO_preTrained/<env>/PPO_<env>_1_0.pth`), 1 M pas chacun, seed 1, paramètres par défaut de
`train.py`. Évaluation sur 100 épisodes, sans bruit d'exploration :

| Labyrinthe | Réussite | Score normalisé D4RL | Vidéo |
|---|---|---|---|
| `maze2d-umaze-v1` | **100 %** | **162,4** | [GIF](../video/PPO_maze2d-umaze-v1.gif) |
| `maze2d-medium-v1` | **100 %** | **180,9** | [GIF](../video/PPO_maze2d-medium-v1.gif) |
| `maze2d-large-v1` | **51 %** | **122,6** | [GIF](../video/PPO_maze2d-large-v1.gif) |

- **umaze, medium** : l'agent rejoint le but et y reste depuis toutes les cellules de départ.
- **large** : réussit depuis les cellules à 4 cases ou moins du but, environ une fois sur deux entre 6 et 14
  cases, et jamais à 15 cases ou plus.
- **Pendant l'entraînement de large**, la réussite moyenne du journal plafonne autour de 60 % dès 200 k pas
  (0,55, 0,60, 0,63 puis 0,56 par tranche de 200 k pas, contre 0,14 sur les 200 premiers k ;
  [journal](../PPO_logs/maze2d-large-v1/PPO_maze2d-large-v1_log_0.csv)). C'est le problème d'exploration de la
  récompense éparse que Diffuser vise à contourner. Sur medium, la moyenne par tranche vaut 1,00 à partir de 600 k pas.

**Balayage d'hyperparamètres** (sur umaze, 5 seeds × 300 k pas). Paramètres retenus : lots de 4096 pas,
10 époques en mini-lots de 64, GAE (λ = 0,95) avec amorçage à la limite de temps, `gamma = 0.995`.
L'ancien modèle umaze (`PPO_maze2d-umaze-v1_0_0.pth` : 1200 pas × 80 époques, `gamma = 0.99`) ne réussissait
que depuis les 2 cellules voisines du but (score 18,3) ; sa réussite d'entraînement reste entre 0,24 et 0,29
sur tout le million de pas ([journal](../PPO_logs/maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_0.csv)), contre 1,00
dès 200 k pas pour les paramètres retenus ([journal](../PPO_logs/maze2d-umaze-v1/PPO_maze2d-umaze-v1_log_1.csv)).

Limites :

- Les évaluations de PPO sur 100 épisodes et le balayage n'ont pas été enregistrés dans un fichier : ces
  chiffres viennent des messages de commit `0d51da8` et `db99591` et du README de l'époque. Seuls les journaux
  d'entraînement sont versionnés.
- Le détail par distance de PPO sur large est qualitatif et ne suit pas les mêmes tranches que Diffuser
  (voir plus bas) ; une évaluation de PPO par distance reste à faire.
- Une seule seed par labyrinthe.

## Diffuser sur umaze

Le code de Diffuser est celui du dépôt d'origine (`third_party/diffuser/`, paramètres d'origine : horizon 128,
64 pas de diffusion). Seed 1 partout.

### Sur CPU : 9 000 et 34 000 pas

Entraînement lancé avec `--steps 50000 --saves 10`, arrêté volontairement à 34 400 pas (moins de 2 % des
2 M de pas de l'article) ; dernier poids complet au pas 34 000.
[Journal](../Diffuser_logs/maze2d-umaze-v1/train_seed1.log).

| Pas d'entraînement | Réussite | Score normalisé D4RL (± erreur-type) | Détail |
|---|---|---|---|
| 0 (non entraîné) | 26 % | -0,5 ± 3,3 | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step0_seed1.csv) |
| 9 000 | 94 % | 112,5 ± 4,0 | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step9000_seed1.csv) |
| **34 000** | **100 %** | **108,8 ± 4,4** | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step34000_seed1.csv) |

- **Non entraîné** (poids d'un entraînement à part d'un seul pas) : le contrôleur va droit vers le but. Seules
  réussissent la cellule du but, (1, 1), à 15 sur 15, et sa voisine (1, 2), à 11 sur 18.
- **Pas 9 000** : les 6 échecs viennent tous de la cellule la plus éloignée, (3, 1), à 8 réussites sur 14.
- **Pas 34 000** : (3, 1) passe à 14 sur 14, mais de justesse : l'agent y reste en moyenne 37 pas au but,
  contre 179 à 218 pas depuis les autres cellules. Le score plus bas qu'au pas 9 000 reste dans l'erreur-type.
- [`eval_30ep_summary.log`](../Diffuser_logs/maze2d-umaze-v1/eval_30ep_summary.log) (30 épisodes par poids,
  pas 9 000 à 29 000) donne 100 % partout, y compris au pas 9 000 où 100 épisodes donnent 94 % :
  30 épisodes sont trop peu pour conclure.
- Les poids de cet entraînement sur CPU ne sont pas versionnés.

### Sur GPU : 2 000 000 de pas

Entraînement complet sur une RTX 2060 (`--steps 2000000 --saves 100`).
[Journal](../Diffuser_logs/maze2d-umaze-v1/train_gpu.log). Dernier poids versionné : `state_1980000.pt`,
écrit au pas réel 1 999 000.

| Modèle | Pas d'entraînement | Réussite | Score normalisé D4RL (± erreur-type) | Détail |
|---|---|---|---|---|
| CPU | 34 000 | 100 % | 108,8 ± 4,4 | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step34000_seed1.csv) |
| **GPU** | **1 999 000** | **99 %** | **110,7 ± 4,1** | [CSV](../Diffuser_logs/maze2d-umaze-v1/eval_step1999000_seed1.csv) |

Référence de l'article : 113,9 ± 3,1.

- Le seul échec part de (3, 1), à 13 sur 14 ; l'agent n'y reste en moyenne que 40 pas au but.
- **Sur umaze, les ~2 M de pas n'apportent aucune différence mesurable par rapport aux 34 000 pas** : un
  épisode d'écart et des scores dans l'erreur-type, avec une seule seed et 100 épisodes.

## Diffuser sur medium et large (499 000 pas)

Entraînements sur la même carte, 500 000 pas chacun (le quart des 2 M de l'article), seed 1, un poids tous les
20 000 pas, paramètres d'origine (medium : horizon 256, large : horizon 384 ; 256 pas de diffusion).
Dernier poids versionné : `state_480000.pt`, écrit au pas réel 499 000.

| Labyrinthe | Réussite | Score normalisé D4RL (± erreur-type) | Cellule du but | Détail |
|---|---|---|---|---|
| `maze2d-medium-v1` | **98 %** | **128,6 ± 2,4** | (6, 6) | [CSV](../Diffuser_logs/maze2d-medium-v1/eval_step499000_seed1.csv) |
| `maze2d-large-v1` | **82 %** | **123,4 ± 6,3** | (7, 9) | [CSV](../Diffuser_logs/maze2d-large-v1/eval_step499000_seed1.csv) |

Réussite selon la distance du départ au but :

| Distance (cases) | medium | large |
|---|---|---|
| 0–4 | 21/21 | 12/15 |
| 5–9 | 70/70 | 36/39 |
| 10–14 | 7/9 | 33/38 |
| 15–19 | — | 1/8 |

**Méthode** : la cellule de départ est la position de départ du CSV (`start_x`, `start_y`) arrondie à l'entier
le plus proche (D4RL tire le départ au centre d'une cellule libre, à ±0,1 près). La distance est la longueur du plus
court chemin en cases, de cette cellule à la cellule du but, en ne passant que par des cellules libres voisines
(haut, bas, gauche, droite) du plan du labyrinthe de D4RL (`MEDIUM_MAZE`, `LARGE_MAZE` dans
`d4rl/pointmaze/maze_model.py`). Les distances sont regroupées par tranches de 5 cases.

- **medium** : les 2 échecs partent tous deux de (5, 1), à 10 cases du but.
- **large** : la réussite baisse avec la distance, et tombe à 1 sur 8 à 15 cases ou plus (7 échecs depuis
  (6, 2), (7, 1) et (5, 2)). 3 échecs partent pourtant à 4 cases ou moins du but : (6, 8) à 2 cases, (5, 8) à
  3 cases et (5, 9) à 4 cases. Ils sont relevés mais n'ont pas été étudiés.
- Dans les deux labyrinthes, aucun épisode raté n'a touché le but (`reached` = 0) : l'agent n'arrive pas,
  plutôt qu'il arrive puis ressort.

## Comparaison avec PPO et l'article

| Labyrinthe | PPO 1 M pas | Diffuser (ce projet) | Diffuser (article, 2 M pas) |
|---|---|---|---|
| umaze | 100 % ; 162,4 | 99 % ; 110,7 ± 4,1 (1 999 000 pas) | 113,9 ± 3,1 |
| medium | 100 % ; 180,9 | 98 % ; 128,6 ± 2,4 (499 000 pas) | 121,5 |
| large | 51 % ; 122,6 | **82 %** ; 123,4 ± 6,3 (499 000 pas) | 123,0 |

Chaque case donne la réussite puis le score normalisé ; l'article ne rapporte que le score.

- **Avec l'article** : au quart des pas d'entraînement, medium dépasse le score de l'article et large l'égale,
  dans l'erreur-type. umaze, entraîné jusqu'au bout, reste dans l'erreur-type de l'article.
- **Avec PPO, sur large** : Diffuser réussit 82 % contre 51 %. Il fait mieux surtout loin du but : PPO ne
  réussit qu'environ une fois sur deux entre 6 et 14 cases et jamais à 15 cases ou plus, alors que Diffuser
  réussit 69 sur 77 entre 5 et 14 cases et 1 sur 8 à 15 cases ou plus. Près du but, PPO réussit toujours,
  alors que Diffuser rate 3 fois sur 15.
- **Avec PPO, sur umaze et medium** : les deux réussissent presque toujours ; PPO obtient un score bien plus
  élevé.
- Limites : une seule seed de chaque côté, Diffuser medium et large à 500 k pas contre 2 M dans l'article,
  et un détail de PPO par distance qualitatif, sans tableau.

## Pourquoi mener avec le taux de réussite

La question du projet est de savoir si l'agent rejoint le but. Le taux de réussite y répond directement ;
le score normalisé, non :

- La récompense est de 1 par pas passé au but. Le score mesure donc surtout **à quelle vitesse** l'agent arrive,
  puis s'il reste au but, et dépend beaucoup de la distance de départ. Il dépasse 100 parce que le contrôleur
  « expert » de D4RL, qui sert de référence, n'est pas optimal.
- **medium** : PPO (180,9) devance largement Diffuser (128,6), alors que les deux réussissent presque toujours.
  PPO est entraîné à maximiser exactement cette récompense, donc à arriver vite. Diffuser, lui, imite les
  trajectoires du jeu de données, produites par le contrôleur de D4RL (explication probable, non vérifiée).
- **large** : les scores sont presque égaux (123,4 contre 122,6), alors que Diffuser réussit 82 % des épisodes
  et PPO 51 %. Les réussites rapides près du but compensent les échecs dans la moyenne.
- L'erreur-type du score est grande sur large (± 6,3), car les scores par épisode vont d'environ 0 (échec, -2,5 au plus bas) à 164.

Le score reste rapporté, car c'est la seule mesure de l'article : il sert à se comparer à l'article,
pas à comparer Diffuser et PPO.

## Figures des plans et multimodalité

Produites par `script/plot_diffuser_plans.py` avec le poids GPU d'umaze (pas réel 1 999 000, seed 1) :

- [`plan_vs_executed_step1999000_seed1.png`](../figures/plan_vs_executed_step1999000_seed1.png) : plan et
  trajet réellement exécuté depuis quatre cellules, dont (3, 1) ;
- [`plan_samples_start3-1_step1999000_seed1.png`](../figures/plan_samples_start3-1_step1999000_seed1.png) :
  12 plans tirés avec le même départ (3, 1) et le même but, sans sélection ;
- [`denoising_start3-1_step1999000_seed1.png`](../figures/denoising_start3-1_step1999000_seed1.png) : un même
  plan, du bruit (t = 64) au plan final (t = 0).

Ce qu'elles montrent : depuis (3, 1), les 12 plans suivent le même couloir, à 0,06 case en moyenne du plan
moyen (0,13 au plus). Ils passent par 4 suites de cases distinctes, parce que 3 plans coupent le coin du mur
central (« touchant un mur » dans le titre).

Ce qu'elles ne montrent pas : **aucune multimodalité, et elles ne permettent pas de conclure qu'il n'y en a
pas**. umaze n'a qu'un seul chemin vers le but : des plans tous semblables y sont attendus. Il faudrait une
expérience dédiée, sur un labyrinthe à plusieurs chemins (medium ou large, avec un départ et un but choisis
pour cela). Aucune figure n'a encore été produite pour medium ou large.

## Détails des entraînements

Tous les entraînements GPU ont tourné sur une RTX 2060 de 6 Go (6,44 Go d'après PyTorch), dans WSL, avec 8 Go
de RAM. Chiffres tirés des journaux ; le débit est la médiane des durées par 100 pas (colonne `t:`), hors arrêts
et hors première ligne de chaque époque.

| Entraînement | Pas | Débit médian | Calcul hors arrêts | Pic de mémoire vidéo | Arrêts |
|---|---|---|---|---|---|
| umaze CPU | 34 400 | 2,4 pas/s | 4,1 h | — | 1 : 624 s au pas 1 800 |
| umaze GPU | 2 000 000 | 20,9 pas/s | 26,2 h | 1,02 Go | 2 : 5,75 h au pas 1 110 500, 1 h au pas 1 375 400 |
| medium GPU | 500 000 | 17,0 pas/s | 7,9 h | 1,08 Go | 2 : 1,1 h au pas 2 300, 53 min au pas 387 100 |
| large GPU | 500 000 | 13,2 pas/s | 10,3 h | 1,14 Go | aucun |

- **Mémoire vidéo** : pic réservé par PyTorch (dernière ligne de chaque journal GPU). Elle n'est pas une
  contrainte : moins de 1,2 Go sur 6,4 Go.
- **Arrêts** : intervalles de 100 pas plus de 10 fois plus longs que la médiane. L'exécution s'est figée, puis a
  repris d'elle-même, sans effet visible sur la perte. La cause n'a pas été établie.
- **Mémoire du jeu de données** : le code d'origine réserve `max_n_episodes × max_path_length` lignes par champ
  (10 000 × 40 000 par défaut), ce qui dépasse 8 Go de RAM pour medium et large. Les valeurs réduites ne perdent
  aucune donnée, car elles restent au-dessus de ce que contient chaque jeu :

  | Labyrinthe | Segment le plus long | `--max_path_length` | Épisodes du tampon | `--max_n_episodes` |
  |---|---|---|---|---|
  | medium | 13 024 pas | 13 056 | 1 317 | 10 000 (défaut) |
  | large | 30 470 pas | 30 496 | 1 062 | 1 100 |

  Segments et épisodes : lignes `Segmented` et `Finalized replay buffer` des journaux. L'entraînement de large a
  été lancé par un script temporaire équivalent à `--max_n_episodes 1100`, option ajoutée ensuite à
  `train_diffuser.py` ; c'est pourquoi elle n'apparaît pas dans les arguments du journal, et pourquoi celui-ci
  commence par deux erreurs de journalisation sans conséquence (« I/O operation on closed file »).
- **Temps de planification** (colonne `plan_seconds` des CSV, un plan par épisode) : en moyenne 0,7 s sur umaze,
  3,8 s sur medium et 4,5 s sur large.

Journaux : [umaze CPU](../Diffuser_logs/maze2d-umaze-v1/train_seed1.log),
[umaze GPU](../Diffuser_logs/maze2d-umaze-v1/train_gpu.log),
[medium](../Diffuser_logs/maze2d-medium-v1/train_gpu.log), [large](../Diffuser_logs/maze2d-large-v1/train_gpu.log).

## Graphes TensorBoard : signification des étiquettes

`script/logs_to_tensorboard.py` crée une exécution par entraînement : `diffuser_<labyrinthe>_gpu_seed1` et
`ppo_*`. L'entraînement d'umaze sur CPU en est exclu volontairement, avec ses évaluations aux pas 9 000 et
34 000 et ses évaluations sur 30 épisodes.

- Lire l'axe **STEP**, le pas réel d'entraînement : les journaux n'ont pas d'horodatage, donc les axes de temps
  n'ont aucun sens.
- `train/logged_loss_last_batch_div_by_2` et `train/a0_loss_last_batch` : valeurs du journal tous les 100 pas,
  sur le dernier lot seulement. La première est divisée par `gradient_accumulate_every` (2), pas la seconde.
- `timing/seconds_per_100_steps_excl_stalls_and_epoch_starts` : **les arrêts sont exclus** (voir le tableau
  ci-dessus), ainsi que la première ligne de chaque époque, où le minuteur vient de repartir (~1 pas mesuré, et
  même -0,82 s au pas 1 470 000 d'umaze).
- `eval_100ep/success_rate`, `reached_rate`, `normalized_score_mean`, `normalized_score_stderr` : une évaluation
  par fichier `eval_step<pas>_seed1.csv` du labyrinthe, placée au pas réel du poids. Une évaluation avec une
  autre `--seed` aurait le préfixe `eval_100ep_seed<N>`. Le suivi est très clairsemé : un point par labyrinthe
  à la fin de l'entraînement.
- **Pas 0 d'umaze** : modèle **non entraîné**, issu d'un entraînement à part d'un seul pas, et non un poids de
  l'entraînement GPU ; il sert de point de départ à la courbe. Une note texte (`notes`) le rappelle dans
  TensorBoard.
- `train_ppo/episode_reward_window_avg`, `success_rate_window_avg`, `reached_rate_window_avg` : moyennes des
  quelques épisodes de chaque intervalle du journal, bruit d'exploration compris. Récompense brute, à ne pas
  comparer aux scores normalisés de Diffuser. `ppo_umaze_log_0_old_params` est l'ancien entraînement d'umaze,
  avant le balayage, et n'a pas de `reached_rate`.

## Limites connues

- **Une seule seed** (1) pour chaque entraînement, de PPO comme de Diffuser, et pour chaque évaluation.
- **umaze n'a pas été évalué à 499 000 pas** : la comparaison au même nombre de pas que medium et large reste à
  faire (`test_diffuser.py --epoch 480000`, sur la seconde machine qui a les poids intermédiaires).
- **Large, 15 cases ou plus** : seulement 8 épisodes, trop peu pour chiffrer la réussite à cette distance.
- **Large, 3 échecs à 4 cases ou moins du but** : relevés, pas étudiés.
- **Étiquettes en retard sur les pas réels** : `state_<N>.pt` est réécrit tous les 1000 pas jusqu'à l'étiquette
  suivante. `state_480000.pt` (medium, large) date donc du pas réel 499 000, `state_1980000.pt` (umaze) du pas
  1 999 000, et dans `eval_30ep_summary.log`, `label=5000` correspond au pas 9 000. Les évaluations sont
  toujours nommées et placées au pas réel.
- **Medium et large à 500 k pas** contre 2 M dans l'article : leurs résultats ne disent rien de l'effet d'un
  entraînement plus long.
- **PPO** : évaluations sur 100 épisodes et balayage non enregistrés dans des fichiers (voir [PPO](#ppo)).
- **Multimodalité** non testée (voir [Figures des plans](#figures-des-plans-et-multimodalité)).
