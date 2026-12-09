"""V?rifie que src.data produit exactement les m?mes splits que results/nada/splits.

Usage:
    python -m src.verifier_splits
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import BASELINE, Config
from .data import clean_dataframe, load_raw_dataframe, split_dataframe


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["text", "label"]].copy()
    out["text"] = out["text"].astype(str)
    out["label"] = out["label"].astype(int)
    return out.reset_index(drop=True)


def main() -> None:
    ref_dir = Path("results/nada/splits")
    refs = {
        "train": ref_dir / "train.csv",
        "validation": ref_dir / "validation.csv",
        "test": ref_dir / "test.csv",
    }
    missing = [name for name, p in refs.items() if not p.exists()]
    if missing:
        raise SystemExit(f"Splits de r?f?rence manquants: {missing}")

    cfg = BASELINE
    # Compatibilité huggingface_hub récent : "imdb" seul n'est plus accepté.
    cfg_donnees = (
        Config.from_dict({**cfg.to_dict(), "dataset_name": "stanfordnlp/imdb"})
        if cfg.dataset_name == "imdb"
        else cfg
    )
    brut = load_raw_dataframe(cfg_donnees)
    propre = clean_dataframe(brut)
    ds = split_dataframe(propre, cfg)

    all_ok = True
    for name, path in refs.items():
        ref = _norm(pd.read_csv(path))
        got = _norm(ds[name].to_pandas())
        same = ref.equals(got)
        status = "IDENTIQUE" if same else "DIFFERENT"
        print(f"{name}: {status} (ref={len(ref)}, got={len(got)})")
        if not same:
            all_ok = False
            if len(ref) != len(got):
                print(f"  -> tailles diff?rentes: ref={len(ref)} got={len(got)}")
            else:
                diff = (ref["label"] != got["label"]).sum()
                diff_text = (ref["text"] != got["text"]).sum()
                print(f"  -> labels diff?rents: {diff}, textes diff?rents: {diff_text}")

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
