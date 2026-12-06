"""Pousse les RÉSULTATS d'un run (petits fichiers seulement) vers GitHub, depuis Kaggle, sans jamais écrire le token.

Le token est lu dans la variable d'environnement GITHUB_TOKEN (ou dans les Secrets Kaggle). Il est transmis à git
par un en-tête HTTP temporaire : il n'est stocké ni dans .git/config ni dans /kaggle/working, et il est masqué dans
les messages d'erreur. Le dépôt est cloné dans /tmp (hors des fichiers de sortie du notebook).

    python -m xbd_v3.push_github --repo-url https://github.com/D3EX/xbd-damage-assessment.git \
        --branch main --src /kaggle/working/runs --dest v3/results \
        --message "v3 : résultats"
"""
import argparse
import base64
import os
import shutil
import subprocess
from pathlib import Path

ALLOWED = {".json", ".csv", ".png", ".md", ".txt", ".npy"}
BLOCKED_PREFIXES = ("X_", "last", "best")           # caches de crops et points de contrôle : jamais sur GitHub
MAX_BYTES = 20 * 1024 * 1024


def get_token():
    tok = os.environ.get("GITHUB_TOKEN", "")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        except Exception:
            tok = ""
    return tok.strip()


def run(cmd, cwd, token="", check=True):
    """Lance git ; l'en-tête d'authentification n'apparaît jamais dans les erreurs affichées."""
    full = list(cmd)
    if token and cmd[0] == "git":
        b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        full = ["git", "-c", f"http.extraheader=AUTHORIZATION: basic {b64}"] + list(cmd[1:])
    r = subprocess.run(full, cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(token, "***") if token else r.stdout + r.stderr
    if check and r.returncode != 0:
        raise RuntimeError(f"échec de : {' '.join(cmd)}\n{out.strip()}")
    return out.strip()


def collect(src: Path, allowed=ALLOWED):
    files = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in allowed or p.name.startswith(BLOCKED_PREFIXES):
            continue
        if p.stat().st_size > MAX_BYTES:
            print(f"ignoré (trop gros) : {p}")
            continue
        files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--src", required=True, type=Path, action="append", help="dossier à envoyer (répétable, voir --dest)")
    ap.add_argument("--dest", required=True, action="append", help="dossier de destination DANS le dépôt (un par --src), ex. results/v3_full")
    ap.add_argument("--code", action="store_true", help="autorise aussi .py / .ipynb / .txt (pour envoyer le code du projet)")
    ap.add_argument("--message", default="Résultats d'un run Kaggle")
    ap.add_argument("--user-name", default="Kaggle runner")
    ap.add_argument("--user-email", default="kaggle-runner@users.noreply.github.com")
    ap.add_argument("--workdir", default="/tmp/push_repo")
    a = ap.parse_args()

    token = get_token()
    if not token and a.repo_url.startswith("http"):
        raise SystemExit("GITHUB_TOKEN introuvable : ajoute-le dans Add-ons > Secrets et coche « Attached ».")
    work = Path(a.workdir)
    shutil.rmtree(work, ignore_errors=True)
    run(["git", "clone", a.repo_url, str(work)], cwd=".", token=token)
    run(["git", "config", "user.name", a.user_name], cwd=work)
    run(["git", "config", "user.email", a.user_email], cwd=work)
    remote_branches = run(["git", "branch", "-r"], cwd=work)
    if f"origin/{a.branch}" in remote_branches:
        run(["git", "checkout", a.branch], cwd=work)
    else:
        run(["git", "checkout", "-b", a.branch], cwd=work)

    if len(a.src) != len(a.dest):
        raise SystemExit("il faut autant de --dest que de --src")
    allowed = ALLOWED | ({".py", ".ipynb"} if a.code else set())
    n = 0
    for src, dst in zip(a.src, a.dest):
        if Path(dst).parts[:1] in (("..",), ()) or Path(dst).is_absolute():
            raise SystemExit(f"destination interdite : {dst}")
        for p in collect(src, allowed):
            t = work / dst / p.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t)
            n += 1
    if n == 0:
        raise SystemExit(f"Aucun fichier à envoyer dans {a.src}")
    for dst in a.dest:
        run(["git", "add", dst], cwd=work)
    if not run(["git", "status", "--porcelain"], cwd=work):
        print("Rien de nouveau à envoyer.")
        return
    run(["git", "commit", "-m", a.message], cwd=work)
    if f"origin/{a.branch}" in remote_branches:
        run(["git", "pull", "--rebase", "origin", a.branch], cwd=work, token=token)
    print(run(["git", "push", "-u", "origin", a.branch], cwd=work, token=token) or "poussé.")
    print(f"{n} fichiers envoyés dans {a.dest} (branche {a.branch}).")


if __name__ == "__main__":
    main()
