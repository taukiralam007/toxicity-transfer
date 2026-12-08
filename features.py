#!/usr/bin/env python3
"""Four molecular representations over one corpus, cached and aligned by cid.

Why this exists
---------------
The null measured in transfer_law.py uses ECFP6 throughout. The obvious
objection is that the noise floor is a fingerprint artefact and a richer
representation would narrow it. This module builds the three alternatives so
that objection can be answered by measurement rather than argument:

    ecfp6       1024-bit Morgan radius 3          (the existing baseline)
    rdkit       ~200 physicochemical descriptors
    mol2vec     300-d substructure embedding
    chemberta   768-d transformer embedding, FROZEN

Every array is written in cid order, so `X[td.tr_i]` works for any TD object
from transfer_law.index_tasks() exactly as `fps[td.tr_i]` already does.

The one thing that must not go wrong
------------------------------------
RDKit descriptors need imputation, a variance filter and standardisation.
Fitting any of those on all compounds leaks the test distribution into the
model, and the leak is invisible in the numbers. Every statistic here is fit
on the TRAIN split only and applied to valid/test. The fitted statistics are
saved alongside the array so a reviewer can check them.

ChemBERTa is deliberately frozen and mean-pooled. Fine-tuning it is a
different experiment with a different noise floor, and mixing the two would
make the comparison with ECFP6 meaningless.

Usage
-----
    python features.py --which rdkit                 # one at a time
    python features.py --which all --gpu 0           # chemberta wants a GPU
    python features.py --report                      # what is cached, and its shape

Writes data/feat_<name>.npy and data/feat_<name>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA, RES = ROOT / "data", ROOT / "results"
CACHE = RES / "corpus_cache.pkl"

NAMES = ("ecfp6", "rdkit", "mol2vec", "chemberta")


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------
def load_corpus(use_cache=True):
    """(comp, tasks_df, fps) with the same cache gnn_null.py uses.

    Reading the same pickle rather than rebuilding guarantees the split and
    the cid numbering are byte-identical to every result already in results/.
    """
    if use_cache and CACHE.exists():
        print(f"loading corpus from {CACHE}", flush=True)
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    print("building corpus (slow on first run) ...", flush=True)
    import transfer_law as T
    out = T.build_corpus()
    RES.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    print(f"cached to {CACHE}", flush=True)
    return out


def _ordered(comp):
    """SMILES and train-mask in cid order."""
    c = comp.sort_values("cid")
    return (c.smiles.to_numpy(dtype=object),
            (c.split.to_numpy() == "train"))


# --------------------------------------------------------------------------
# Fit-on-train post-processing, shared by every dense representation
# --------------------------------------------------------------------------
def finalise(X, train_mask, name, var_floor=1e-8):
    """Impute -> variance filter -> standardise, all fit on train rows only.

    Returns (X_out, meta). Columns that are constant on train are dropped:
    they carry nothing and would divide by ~0 in the scaler.
    """
    X = np.asarray(X, dtype=np.float64)
    X[~np.isfinite(X)] = np.nan

    med = np.nanmedian(X[train_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)

    sd = X[train_mask].std(axis=0)
    keep = sd > var_floor
    if not keep.any():
        raise RuntimeError(f"{name}: every column constant on train")
    X, sd = X[:, keep], sd[keep]
    mu = X[train_mask].mean(axis=0)
    X = ((X - mu) / sd).astype(np.float32)

    dropped = int((~keep).sum())
    print(f"  {name}: {X.shape[1]} columns kept, {dropped} dropped "
          f"(constant on train)", flush=True)
    return X, dict(kept=keep.tolist(), median=med.tolist(),
                   mean=mu.tolist(), sd=sd.tolist(), dropped=dropped)


# --------------------------------------------------------------------------
# The four representations
# --------------------------------------------------------------------------
def build_ecfp6(smiles, train_mask, fps, **_):
    """Already built by transfer_law.build_corpus; stored here for symmetry.

    Left as raw uint8 bits. Standardising a fingerprint would change the
    baseline the paper already reports, so this one is passed through.
    """
    return np.asarray(fps, dtype=np.uint8), dict(note="raw bits, not scaled")


def build_rdkit(smiles, train_mask, **_):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")

    desc = list(Descriptors._descList)
    names = [n for n, _ in desc]
    print(f"  computing {len(names)} RDKit descriptors over "
          f"{len(smiles)} compounds ...", flush=True)

    X = np.full((len(smiles), len(desc)), np.nan)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for j, (_, fn) in enumerate(desc):
            try:
                X[i, j] = fn(m)
            except Exception:
                pass            # a descriptor that throws is a NaN, imputed below
        if (i + 1) % 20000 == 0:
            print(f"    {i + 1}/{len(smiles)}", flush=True)

    X, meta = finalise(X, train_mask, "rdkit")
    meta["descriptor_names"] = names
    return X, meta


def build_mol2vec(smiles, train_mask, model_path=None, **_):
    """300-d Mol2Vec. Needs gensim and the pretrained model.

    The model is not redistributed here. Fetch it once:
        https://github.com/samoturk/mol2vec  ->  examples/models/model_300dim.pkl
    and put it at data/model_300dim.pkl (or pass --mol2vec-model).

    Unknown substructure identifiers map to the model's UNK vector, which is
    what the reference implementation does; a molecule with no known
    identifiers at all becomes zeros and is imputed by finalise().
    """
    try:
        from gensim.models import word2vec
    except ImportError:
        raise SystemExit("mol2vec needs gensim:  pip install gensim")
    try:
        from mol2vec.features import mol2alt_sentence
    except ImportError:
        raise SystemExit("mol2vec needs the mol2vec package:  pip install mol2vec")
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    path = Path(model_path or (DATA / "model_300dim.pkl"))
    if not path.exists():
        raise SystemExit(f"pretrained Mol2Vec model not found at {path}\n"
                         "see the docstring of build_mol2vec for where to get it")
    model = word2vec.Word2Vec.load(str(path))
    dim = model.wv.vector_size
    unk = model.wv["UNK"] if "UNK" in model.wv else np.zeros(dim, np.float32)

    X = np.zeros((len(smiles), dim), np.float64)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        vecs = [model.wv[w] if w in model.wv else unk
                for w in mol2alt_sentence(m, 1)]
        if vecs:
            X[i] = np.sum(vecs, axis=0)
        if (i + 1) % 20000 == 0:
            print(f"    {i + 1}/{len(smiles)}", flush=True)

    return finalise(X, train_mask, "mol2vec")


def build_chemberta(smiles, train_mask, gpu=None, model_id=None,
                    batch=64, **_):
    """Frozen ChemBERTa, mean-pooled over the attention mask.

    Mean pooling rather than the CLS token: ChemBERTa-77M-MLM is trained with
    a masked-LM objective and has no sentence-level CLS supervision, so the
    CLS vector is not a sequence summary. Pooling over real tokens only (the
    mask) keeps padding out of the mean.
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        raise SystemExit("chemberta needs:  pip install torch transformers")

    mid = model_id or "DeepChem/ChemBERTa-77M-MLM"
    dev = (f"cuda:{gpu}" if gpu is not None and torch.cuda.is_available()
           else "cpu")
    print(f"  {mid} on {dev}", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid).to(dev).eval()
    dim = model.config.hidden_size

    X = np.zeros((len(smiles), dim), np.float64)
    with torch.no_grad():
        for k in range(0, len(smiles), batch):
            chunk = [str(s) for s in smiles[k:k + batch]]
            enc = tok(chunk, padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            X[k:k + batch] = ((h * m).sum(1) /
                              m.sum(1).clamp(min=1)).cpu().numpy()
            if (k + batch) % 20000 < batch:
                print(f"    {min(k + batch, len(smiles))}/{len(smiles)}",
                      flush=True)

    return finalise(X, train_mask, "chemberta")


BUILDERS = dict(ecfp6=build_ecfp6, rdkit=build_rdkit,
                mol2vec=build_mol2vec, chemberta=build_chemberta)


# --------------------------------------------------------------------------
# Load side, used by mt_bench.py
# --------------------------------------------------------------------------
def path_for(name):
    return DATA / f"feat_{name}.npy"


def load(name):
    p = path_for(name)
    if not p.exists():
        raise SystemExit(f"{p} not built yet -- run: python features.py --which {name}")
    return np.load(p)


def available():
    return [n for n in NAMES if path_for(n).exists()]


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all",
                    help="comma-separated: " + ",".join(NAMES) + ", or all")
    ap.add_argument("--gpu", type=int, default=None, help="for chemberta")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--mol2vec-model", default=None)
    ap.add_argument("--chemberta-model", default=None)
    ap.add_argument("--force", action="store_true", help="rebuild if cached")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)

    if a.report:
        for n in NAMES:
            p = path_for(n)
            if p.exists():
                X = np.load(p, mmap_mode="r")
                print(f"{n:11s} {X.shape}  {X.dtype}  {p.stat().st_size/1e6:.1f} MB")
            else:
                print(f"{n:11s} not built")
        return

    want = NAMES if a.which == "all" else tuple(
        s.strip() for s in a.which.split(","))
    bad = [w for w in want if w not in BUILDERS]
    if bad:
        raise SystemExit(f"unknown representation(s): {bad}")

    comp, tasks_df, fps = load_corpus()
    smiles, train_mask = _ordered(comp)
    print(f"corpus: {len(smiles)} compounds, {train_mask.sum()} in train\n")

    for name in want:
        p = path_for(name)
        if p.exists() and not a.force:
            print(f"{name}: cached, skipping (--force to rebuild)")
            continue
        print(f"{name}:", flush=True)
        X, meta = BUILDERS[name](
            smiles, train_mask, fps=fps, gpu=a.gpu, batch=a.batch,
            model_path=a.mol2vec_model, model_id=a.chemberta_model)
        if len(X) != len(smiles):
            raise RuntimeError(f"{name}: {len(X)} rows for {len(smiles)} compounds")
        np.save(p, X)
        meta.update(name=name, n_compounds=int(len(X)), dim=int(X.shape[1]),
                    dtype=str(X.dtype), fit_on="train split only")
        with open(DATA / f"feat_{name}.json", "w") as fh:
            json.dump(meta, fh)
        print(f"  wrote {p}  {X.shape}\n", flush=True)


if __name__ == "__main__":
    main()
