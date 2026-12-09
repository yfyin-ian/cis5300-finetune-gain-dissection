"""Does the MedMCQA probe gain shrink when the probe is fitted on as few items as mmlu_nonmed_dev or medqa_dev have?

Fits the probe on a hash-chosen subset of medmcqa_dev (layer and lambda chosen
on the subset's inner 20%) and scores the rest of medmcqa_dev, for the base and
fine-tuned models, three subsets per size. Needs the cached medmcqa_dev plain
features of both models (code/probe_knowledge.py extract).

Usage, from the repository root:
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync python \\
        research/format-vs-knowledge/experiments/2026-12-09-knowledge-probe/small_split_check.py
"""
import sys, json, hashlib
import numpy as np, torch
sys.path.insert(0, "code")
import probe_knowledge as pk

for n_train in [1000, 1301, 4000]:
    for seed in ["a", "b", "c"]:
        accs = {}
        for tag in ["base", "finetuned"]:
            f, ids, y = pk.load_features(tag, "data/splits/medmcqa_dev.jsonl", "plain")
            key = np.array([int(hashlib.sha256((seed + i).encode()).hexdigest(), 16) for i in ids], dtype=object)
            order = np.argsort([int(k % (10**12)) for k in key])
            tr, te = np.sort(order[:n_train]), np.sort(order[n_train:])
            ft = pk.to_device(f, "cuda")
            ids_tr = [ids[i] for i in tr]
            table = pk.select_and_fit(ft, y, tr, pk.inner_mask(ids_tr), pk.LAMBDAS, "cuda")
            layer, j = pk.best_pair(table)
            s = pk.fit_and_score(ft, y, tr, ft, te, layer, pk.LAMBDAS[j], "cuda")
            accs[tag] = (float((s.argmax(-1) == y[te]).mean()), layer + 1, pk.LAMBDAS[j])
            del ft; torch.cuda.empty_cache()
        print(n_train, seed, {k: (round(100*v[0], 2), v[1], v[2]) for k, v in accs.items()},
              "gain", round(100*(accs["finetuned"][0]-accs["base"][0]), 2), flush=True)
