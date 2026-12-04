# Lancer xbd_v2 sur Kaggle SANS rien importer, et pousser les résultats sur GitHub

Prérequis (une seule fois)
1. GitHub : Settings > Developer settings > Personal access tokens > Tokens (classic) > Generate new token (classic).
   Note « kaggle-xbd », expiration 7 jours, cocher UNIQUEMENT `repo`. Copier le token (commence par ghp_), il ne s'affiche qu'une fois.
2. Kaggle (notebook ouvert) : Add-ons > Secrets > Add secret. Label `GITHUB_TOKEN`, valeur = le token. Cocher « Attached ».
3. Kaggle, panneau Settings : Accelerator = GPU T4 x2, Internet = On. Add Input : le dataset xBD.

Cellules à exécuter dans l'ordre (adapter REPO et BRANCH)

--- cellule 1 : récupérer le code depuis GitHub (le token ne s'affiche pas) ---
import os, base64, subprocess
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
os.environ["GITHUB_TOKEN"] = tok
REPO, BRANCH = "https://github.com/D3EX/xbd-damage-assessment.git", "feature/arch-v2"
hdr = "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{tok}".encode()).decode()
r = subprocess.run(["git", "-c", f"http.extraheader={hdr}", "clone", "--branch", BRANCH, REPO, "/kaggle/working/code"],
                   capture_output=True, text=True)
print((r.stdout + r.stderr).replace(tok, "***"))

--- cellule 2 : installation et contrôles ---
!pip -q install timm xgboost shapely
%cd /kaggle/working/code
!nvidia-smi | head -12
!ls /kaggle /kaggle/input; df -h /kaggle/working /kaggle/temp /tmp 2>/dev/null

--- cellule 3 : index (compare tes effectifs à ceux de la fiche de thème) ---
!python -m xbd_v2.index --root /kaggle/input --out /kaggle/working/v2/index.csv

--- cellule 4 : cache de crops (si /kaggle/temp n'existe pas, remplacer par /tmp/cache) ---
!python -m xbd_v2.cache --index /kaggle/working/v2/index.csv --out /kaggle/temp/cache --parts tr val test
!python -m xbd_v2.viz --cache /kaggle/temp/cache --part val --n 10

--- cellule 5 : test rapide (2-3 min) AVANT le vrai entraînement ---
!python -m xbd_v2.train --cache /kaggle/temp/cache --out /kaggle/working/runs/smoke --name smoke --steps 100 --eval-every 50 --tta 1 --predict-parts val

--- cellule 6a : modèle 1 = ViT DINOv2 + cross-attention + masque + 2 échelles (Save & Run All pour qu'il tourne sans toi) ---
!python -m xbd_v2.train --arch vit  --cache /kaggle/temp/cache --out /kaggle/working/runs/v2_vit  --name v2_vit

--- cellule 6b : modèle 2 = U-Net siamois ResNet34 (autre famille : sert aussi à l'ensemble) ---
!python -m xbd_v2.train --arch unet --cache /kaggle/temp/cache --out /kaggle/working/runs/v2_unet --name v2_unet
(variante plus grosse : ajouter  --backbone resnet50.a1_in1k )

--- cellule 7 : ensemble des deux modèles + rapport complet (macro-F1, IC95 %, matrice de confusion, par événement) ---
!python -m xbd_v2.evaluate ensemble --runs /kaggle/working/runs/v2_vit:v2_vit /kaggle/working/runs/v2_unet:v2_unet --parts val test --out /kaggle/working/runs/ens --name ens
!python -m xbd_v2.evaluate report --dir /kaggle/working/runs/ens --name ens --part test --config /kaggle/working/runs/v2_vit/config.json

--- cellule 8 : contexte des bâtiments voisins (CPU, quelques minutes) ---
!python -m xbd_v2.context --dir /kaggle/working/runs/ens --name ens --config /kaggle/working/runs/v2_vit/config.json
!python -m xbd_v2.evaluate report --dir /kaggle/working/runs/ens --name ensctx --part test

--- cellule 9 : comparer avec le modèle de ton coéquipier (mêmes bâtiments, jointure par uid) ---
# demande-lui son fichier de prédictions test (.npy) et son cache/test/meta.csv (avec une colonne uid)
!python -m xbd_v2.evaluate compare --a /kaggle/working/runs/ens/preds_ensctx_test.csv --b-pred /kaggle/input/<son-dataset>/test_pred.npy --b-meta /kaggle/input/<son-dataset>/meta.csv

--- cellule 10 (optionnelle) : protocole B, ouragan jamais vu (le vrai test de généralisation) ---
!python -m xbd_v2.train --arch vit --protocol B --heldout hurricane-matthew --b-variant hurricanes --photo strong --sampler cell_sqrt --steps 3000 --cache /kaggle/temp/cache --out /kaggle/working/runs/b_matthew --name b_matthew --predict-parts test
(refaire avec hurricane-michael et hurricane-harvey)

--- cellule 11 : pousser TOUS les résultats (jamais les poids ni les crops) ---
!rm -rf /kaggle/working/runs/smoke
!python -m xbd_v2.push_github --repo-url https://github.com/D3EX/xbd-damage-assessment.git --branch feature/arch-v2 --src /kaggle/working/runs --dest results_v2 --message "Résultats v2 : ViT, U-Net, ensemble, contexte"

Évaluation finale (UNE SEULE FOIS, à la toute fin) : construire le bloc hold puis prédire
!python -m xbd_v2.cache --index /kaggle/working/v2/index.csv --out /kaggle/temp/cache --parts hold
!python -m xbd_v2.predict --run /kaggle/working/runs/v2_vit --cache /kaggle/temp/cache --parts hold
