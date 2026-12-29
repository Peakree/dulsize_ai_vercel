"""Latih model DULSIZE AI (Proposal bab 5.3 - 5.4).  Jalankan: python train.py
Bersihkan data -> buang duplikat -> bagi 80/20 stratified -> bandingkan KNN, Decision Tree,
Random Forest (grid search) dan Random Forest + Algoritma Genetik -> simpan model.pkl."""
import json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from agent import SizeModel
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
FEATURES = ["weight", "age", "height"]
ORDER = ["XXS", "S", "M", "L", "XL", "XXL", "XXXL"]
DATASETS = {"lokal": "final_test.csv", "luar": "brand_luar.csv"}
SEED = 42


class DatasetManager:
    def __init__(self, brand):
        self.brand, self.file_path = brand, ROOT / "data" / DATASETS[brand]
        self.features, self.target, self.info = FEATURES, "size", {}

    def load(self):
        return pd.read_csv(self.file_path)

    def clean(self, df, dedup=True):
        n0 = len(df)
        df = df.dropna(subset=self.features + [self.target])
        n1 = len(df)
        bmi = df.weight / (df.height / 100) ** 2
        df = df[df.age.between(10, 100) & bmi.between(12, 60)]
        n2 = len(df)
        if dedup:
            df = df.drop_duplicates(subset=self.features + [self.target])
        self.info = {"awal": n0, "nilai_kosong_dibuang": n0 - n1, "pencilan_dibuang": n1 - n2,
                     "duplikat_dibuang": n2 - len(df), "bersih": len(df)}
        return df.reset_index(drop=True)

    def split(self, df):
        return train_test_split(df, test_size=0.2, stratify=df[self.target], random_state=SEED)


class EvaluationReport:
    @staticmethod
    def generate(y_true, y_pred):
        rank = {s: i for i, s in enumerate(ORDER)}
        diff = np.array([abs(rank[a] - rank[b]) for a, b in zip(y_true, y_pred)])
        labels = [s for s in ORDER if s in set(y_true)]
        return {"accuracy": float(accuracy_score(y_true, y_pred)),
                "tolerance_accuracy": float((diff <= 1).mean()),
                "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
                "labels": labels,
                "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


# ---------- Algoritma Genetik (bab 5.4.2) ----------
GENES = [("n_estimators", [25, 50, 75, 100, 125, 150, 175, 200]),
         ("max_depth", [3, 4, 5, 6, 7, 8, 10, 12]),
         ("min_samples_leaf", [1, 2, 5, 10, 20, 30, 40, 60]),
         ("max_features", [1, "sqrt", 2, None])]
BITS = [3, 3, 3, 2]
LENGTH = sum(BITS) + len(FEATURES)          # 11 bit hyperparameter + 3 bit seleksi fitur


def decode(chrom):
    params, i = {}, 0
    for (name, values), b in zip(GENES, BITS):
        params[name] = values[int("".join(map(str, chrom[i:i + b])), 2)]
        i += b
    cols = [f for f, bit in zip(FEATURES, chrom[i:]) if bit] or ["weight"]
    if params["max_features"] == 2 and len(cols) < 2:
        params["max_features"] = 1
    return params, cols


def genetic_search(train, pop_size=14, pc=0.8, pm=0.05, t=3, max_gen=50, patience=10):
    rng, cache = random.Random(SEED), {}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def fitness(chrom):
        params, cols = decode(chrom)
        key = (tuple(sorted((k, str(v)) for k, v in params.items())), tuple(cols))
        if key not in cache:
            model = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
            X = StandardScaler().fit_transform(train[cols].values)
            cache[key] = cross_val_score(model, X, train["size"], cv=cv).mean()
        return cache[key]

    pop = [[rng.randint(0, 1) for _ in range(LENGTH)] for _ in range(pop_size)]
    best, best_fit, stale, history = None, -1, 0, []
    for gen in range(1, max_gen + 1):
        scored = [(fitness(c), c) for c in pop]
        top_fit, top = max(scored, key=lambda s: s[0])
        if top_fit > best_fit + 1e-4:
            best, best_fit, stale = top[:], top_fit, 0
        else:
            stale += 1
        history.append(round(float(best_fit), 5))
        print(f"  generasi {gen:2d}  fitness terbaik {best_fit:.4f}", flush=True)
        if stale >= patience:
            break
        select = lambda: max(rng.sample(scored, t), key=lambda s: s[0])[1]   # tournament t=3
        nxt = [best[:]]                                                       # elitisme
        while len(nxt) < pop_size:
            a, b = select()[:], select()[:]
            if rng.random() < pc:                                             # single-point crossover
                cut = rng.randint(1, LENGTH - 1)
                a, b = a[:cut] + b[cut:], b[:cut] + a[cut:]
            for child in (a, b):
                nxt.append([bit ^ (rng.random() < pm) for bit in child])      # bit-flip mutation
        pop = nxt[:pop_size]
    params, cols = decode(best)
    return params, cols, {"fitness_cv": float(best_fit), "generasi": len(history), "riwayat": history}


def evaluate(model, train, test, cols):
    sc = StandardScaler().fit(train[cols].values)
    t0 = time.time()
    model.fit(sc.transform(train[cols].values), train["size"])
    secs = time.time() - t0
    report = EvaluationReport.generate(test["size"].tolist(), model.predict(sc.transform(test[cols].values)).tolist())
    return model, sc, report, secs


def train_brand(brand, size_model=None):
    size_model = size_model or SizeModel(autoload=False)
    dm = DatasetManager(brand)
    df = dm.clean(dm.load())
    train, test = dm.split(df)
    feedback = ROOT / "data" / "feedback.csv"           # tahap Learn: umpan balik hanya masuk data latih
    n_fb = 0
    if feedback.exists():
        fb = pd.read_csv(feedback)
        fb = fb[fb.brand == brand][FEATURES + ["size"]].dropna()
        n_fb = len(fb)
        if n_fb:
            train = pd.concat([train, fb], ignore_index=True)
    print(f"[{brand}] {dm.info} | latih={len(train)} uji={len(test)} umpan_balik={n_fb}")

    results = {}
    searches = [
        ("K-Nearest Neighbors", KNeighborsClassifier(), {"n_neighbors": [5, 15, 31, 61], "weights": ["uniform", "distance"]}),
        ("Decision Tree", DecisionTreeClassifier(random_state=SEED), {"max_depth": [3, 5, 7, 10, None], "min_samples_leaf": [1, 10, 30]}),
        ("Random Forest (grid search)", RandomForestClassifier(n_estimators=100, random_state=SEED), {"max_depth": [5, 8, 12], "min_samples_leaf": [5, 20, 40]}),
    ]
    for name, est, grid in searches:
        t0 = time.time()
        gs = GridSearchCV(est, grid, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
        gs.fit(StandardScaler().fit_transform(train[FEATURES].values), train["size"])
        secs = time.time() - t0
        _, _, rep, _ = evaluate(gs.best_estimator_, train, test, FEATURES)
        results[name] = {**rep, "detik": secs, "params": gs.best_params_}
        print(f"  {name}: {rep['accuracy']:.4f} / {rep['tolerance_accuracy']:.4f}")

    t0 = time.time()
    params, cols, ga = genetic_search(train)
    secs = time.time() - t0
    model, scaler, rep, _ = evaluate(RandomForestClassifier(random_state=SEED, **params), train, test, cols)
    results["Random Forest + GA"] = {**rep, "detik": secs, "params": params, "fitur": cols, "ga": ga}
    print(f"  RF+GA: {rep['accuracy']:.4f} / {rep['tolerance_accuracy']:.4f} {params} {cols}")

    bundle = size_model.train(brand, train, params, cols, seed=SEED)
    return bundle, {"data": dm.info, "latih": len(train), "uji": len(test), "umpan_balik": n_fb, "hasil": results}


if __name__ == "__main__":
    size_model, report = SizeModel(autoload=False), {}
    for brand in DATASETS:
        _, report[brand] = train_brand(brand, size_model)
    size_model.save()
    (ROOT / "evaluasi.json").write_text(json.dumps(report, indent=1, default=str))
    lines = ["# Evaluasi model (data unik, uji 20%)"]
    for brand, r in report.items():
        lines += ["", f"## {brand}", f"Data: {r['data']}. Latih {r['latih']}, uji {r['uji']}.", "",
                  "| Algoritma | Akurasi tepat | Toleransi ±1 | Weighted F1 | Waktu latih/optimasi |", "|---|---|---|---|---|"]
        for n, m in r["hasil"].items():
            lines.append(f"| {n} | {m['accuracy']:.2%} | {m['tolerance_accuracy']:.2%} | {m['f1']:.2%} | {m['detik']:.0f} detik |")
        best = r["hasil"]["Random Forest + GA"]
        lines += ["", f"Konfigurasi GA: {best['params']}, fitur {best['fitur']}, {best['ga']['generasi']} generasi.",
                  "", "Confusion matrix (baris = asli, kolom = prediksi): " + ", ".join(best["labels"]), "```"]
        lines += [" ".join(f"{v:5d}" for v in row) for row in best["confusion_matrix"]] + ["```"]
    (ROOT / "laporan_evaluasi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
