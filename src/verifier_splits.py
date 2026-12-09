import os, subprocess, json, shutil, time
import numpy as np, pandas as pd
from getpass import getpass

REPO   = "transformer-hyperparam-study"
BRANCH = "nada/baseline-v2"                      # nouveau nom, jamais utilisé
TOKEN  = getpass("Token GitHub : ")
URL    = f"https://{TOKEN}@github.com/jaouheraya12-create/transformer-hyperparam-study.git"

if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", URL], check=True)
git = lambda *a: subprocess.run(["git", "-C", REPO, *a], check=True)
git("remote", "set-url", "origin", URL)
git("config", "user.name", "Nada")
git("config", "user.email", "ton.email@exemple.com")   # l'email de ton compte GitHub
git("switch", "main"); git("pull", "origin", "main")
git("switch", "-c", BRANCH)

OUT = f"{REPO}/results/nada"
os.makedirs(f"{OUT}/figures", exist_ok=True)
os.makedirs(f"{OUT}/splits", exist_ok=True)      # pas "data/" : ignoré par .gitignore