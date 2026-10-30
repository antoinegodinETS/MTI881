# Code tiers : Diffuser

Ce dossier contient du code **réutilisé**, pas du code de l'équipe.

- Dépôt : <https://github.com/jannerm/diffuser>
- Branche : `maze2d`
- Commit : `13b4d404bdbd9d0d74c08d5a51ee39f84e765830`
- Licence : MIT (Phil Wang ; Michael Janner et Yilun Du), voir [`LICENSE`](LICENSE)
- Article : Janner, Du, Tenenbaum et Levine, *Planning with Diffusion for Flexible Behavior Synthesis*, ICML 2022

## Fichiers copiés

Copie du commit ci-dessus (`git archive`) : le paquet `diffuser/`, `config/maze2d.py`,
`scripts/train.py`, `scripts/plan_maze2d.py` et `LICENSE`. Les autres fichiers du dépôt d'origine
(Azure, notebook, Docker) ne sont pas repris.

## Modifications locales

Le commit `Vendor Diffuser maze2d branch` contient la copie intacte ; `git diff` à partir de ce commit
sur ce dossier montre exactement ce qui suit.

| Fichier | Modification | Raison |
|---|---|---|
| `diffuser/utils/arrays.py` | `DEVICE` choisit le CPU sans CUDA ; `batch_to_device` l'utilise par défaut | le code d'origine exige `cuda:0` |
| `diffuser/utils/training.py` | `render_samples` utilise `DEVICE` ; `load` charge les poids sur `DEVICE` | idem, et un modèle entraîné sur GPU doit se charger sur CPU |
| `diffuser/guides/policies.py` | les conditions vont sur le périphérique du modèle | idem |
| `diffuser/utils/serialization.py` | `load_diffusion` remplace le périphérique enregistré dans les configurations par `DEVICE` | un modèle entraîné sur GPU doit se charger sur CPU |
| `config/maze2d.py` | `max_path_length: 4096` pour `maze2d-umaze-v1` (40000 par défaut) | le tampon de 40000 pas épuise les 7 Go de RAM ; le plus long segment d'umaze fait 3992 pas, donc les données d'entraînement ne changent pas |

## Code de l'équipe

`script/train_diffuser.py` lance `scripts/train.py` sans le modifier. `script/test_diffuser.py` reprend
la boucle d'évaluation de `script/test.py` et réutilise de Diffuser le chargement du modèle
(`load_diffusion`), `Policy` et le contrôleur de `scripts/plan_maze2d.py`.

## Écarts avec l'environnement d'origine

Diffuser épingle `gym==0.18.0`, `mujoco-py==2.0.2.13`, `torch==1.9.1` et Python 3.8. Ici, il tourne dans
l'environnement `mti881` du projet (Python 3.9, `gym==0.23.1`, `mujoco-py` 2.1, `torch` 2.8 CPU), avec
en plus `einops`, `typed-argument-parser`, `gitpython` et `scikit-video`. `environment-gpu.yml` ne change
que `torch`.
