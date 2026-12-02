"""Tables (Turkish, for the professor), statistics and convergence figures for stages 1-4.

  python scripts/protocol_v2/summarize.py            # -> results/protocol_v2/summary.md + figures
"""
from __future__ import annotations

import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

STAGES = [("init", "Init", "Aşama 2: başlatma stratejileri (I1–I5), uygunluk F1, DE"),
          ("fitness", "Fitness function", "Aşama 3: uygunluk fonksiyonları (F1–F3)"),
          ("deode", "Optimizer", "Aşama 4: DE ve ODE"),
          ("deode_F2", "Optimizer", "Aşama 4b: DE ve ODE, uygunluk F2 ile (ek deney)")]


def ms(s, d=4):
    return f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}" if len(s) > 1 else f"{s.mean():.{d}f}"


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = running
    return out


def wil(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return 1.0 if np.allclose(a, b) else float(wilcoxon(a, b, zero_method="zsplit").pvalue)


def jaccard_stability(masks) -> float:
    """Mean pairwise Jaccard similarity of the selected subsets over the runs (1 = always the same)."""
    vals = []
    for a, b in itertools.combinations(masks, 2):
        union = np.logical_or(a, b).sum()
        vals.append(np.logical_and(a, b).sum() / union if union else 1.0)
    return float(np.mean(vals)) if vals else float("nan")


def evals_to_best(history) -> int:
    final = history[-1][1]
    return next(e for e, f in history if f <= final + 1e-12)


def stage1(root, md):
    d = os.path.join(root, "stage1")
    t = pd.read_csv(os.path.join(d, "stage1_test_runs.csv"))
    ch = pd.read_csv(os.path.join(d, "stage1_chosen_params.csv"))
    md += ["## Aşama 1: tüm öznitelikler, varsayılan ve ayarlanmış hiperparametreler\n",
           "CV Macro-F1: eğitim kümesinde 5 katlı CV (karar bunun üzerinden). Test sütunları: 30 tohumun ortalaması ± std.\n",
           "| Veri | Model | Ayar | CV Macro-F1 | Test Macro-F1 | Balanced acc | ROC-AUC | Accuracy | Eğitim süresi (s) | Ayar süresi (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    best = {}
    for (ds, model), g in t.groupby(["Dataset", "Model"]):
        tt = ch[(ch.Dataset == ds) & (ch.Model == model)]["Tuning time (s)"].iloc[0]
        for opt in ["Default", "Chosen"]:
            r = g[g.Option == opt]
            label = "varsayılan" if opt == "Default" else f"seçilen ({'Optuna' if r['Chosen from'].iloc[0] == 'Optuna' else 'varsayılan'})"
            md.append(f"| {ds} | {model} | {label} | {r['CV Macro-F1'].iloc[0]:.4f} ± {r['CV std'].iloc[0]:.4f} | "
                      f"{ms(r['Macro-F1'])} | {ms(r['Balanced acc'])} | {ms(r['ROC-AUC'])} | {ms(r['Accuracy'])} | "
                      f"{r['Fit time (s)'].mean():.3f} | {tt if opt == 'Chosen' else 0:.1f} |")
        best.setdefault(ds, []).append((g[g.Option == "Chosen"]["CV Macro-F1"].iloc[0], model))
    for ds, lst in best.items():
        cv, model = max(lst)
        md.append(f"\n**{ds} için seçilen sınıflandırıcı: {model}** (en yüksek CV Macro-F1 = {cv:.4f}). "
                  "Seçimde test kümesi kullanılmadı.\n")


def stage_block(root, key, col, title, md, figs):
    d = os.path.join(root, f"stage_{key}")
    stage = key.split("_")[0]                 # stage_deode_F2 holds stage_deode_* files
    path = os.path.join(d, f"stage_{stage}_runs.csv")
    if not os.path.exists(path):
        md.append(f"## {title}\n\nHenüz çalıştırılmadı.\n")
        return
    df = pd.read_csv(path)
    hist = pd.read_pickle(os.path.join(d, f"stage_{stage}_histories.pkl"))
    hmap = {(h["Dataset"], h[col], h["Run"]): h for h in hist}
    fixed = {"deode_F2": f"başlatma {df['Init'].iloc[0]}, uygunluk {df['Fitness function'].iloc[0]}",
             "init": "uygunluk " + df["Fitness function"].iloc[0],
             "fitness": "başlatma " + df["Init"].iloc[0],
             "deode": f"başlatma {df['Init'].iloc[0]}, uygunluk {df['Fitness function'].iloc[0]}"}[key]
    md += [f"## {title}\n", f"Sabit: sınıflandırıcı {df['Model'].iloc[0]} (Aşama 1), {fixed}, NP=20, 1000 değerlendirme, 30 koşu.\n",
           "| Varyant | Test Macro-F1 | Balanced acc | ROC-AUC | CV Macro-F1 (eğitim) | Seçilen oran | Kararlılık (Jaccard) | En iyiye ulaşma (değ.) | Arama süresi (s) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for ds, g in df.groupby("Dataset"):
        variants = list(dict.fromkeys(g[col]))
        for v in variants:
            r = g[g[col] == v].sort_values("Run")
            masks = [hmap[(ds, v, run)]["mask"] for run in r.Run]
            e2b = [evals_to_best(hmap[(ds, v, run)]["history"]) for run in r.Run]
            md.append(f"| {v} | {ms(r['Macro-F1'])} | {ms(r['Balanced acc'])} | {ms(r['ROC-AUC'])} | "
                      f"{ms(r['CV Macro-F1 (train)'])} | {ms(r['Selected ratio'], 3)} | {jaccard_stability(masks):.3f} | "
                      f"{np.mean(e2b):.0f} | {r['Search time (s)'].mean():.1f} |")
        if key == "init":
            md += ["\nBaşlangıç popülasyonunun kalitesi (optimizasyondan önce):\n",
                   "| Varyant | En iyi başlangıç uygunluğu | Ortalama başlangıç uygunluğu | En iyi başlangıç CV Macro-F1 | Ortalama seçilen oran |",
                   "|---|---|---|---|---|"]
            for v in variants:
                r = g[g[col] == v]
                md.append(f"| {v} | {ms(r['Init best fitness'])} | {ms(r['Init mean fitness'])} | "
                          f"{ms(r['Init best CV Macro-F1'])} | {r['Init mean selected ratio'].mean():.3f} |")
        # statistics on paired runs
        md.append("")
        for metric in ["Macro-F1", "Selected ratio", "CV Macro-F1 (train)"]:
            piv = g.pivot(index="Run", columns=col, values=metric)[variants]
            line = f"- **{metric}**: "
            if len(variants) > 2:
                try:
                    p = friedmanchisquare(*[piv[v] for v in variants]).pvalue
                    line += f"Friedman p = {p:.3g}; "
                except ValueError:
                    line += "Friedman: tüm değerler eşit; "
            base = variants[0]
            raw = {v: wil(piv[v], piv[base]) for v in variants[1:]}
            adj = holm(raw) if len(raw) > 1 else raw
            line += "; ".join(f"{v} vs {base}: Wilcoxon p = {raw[v]:.3g}" + (f" (Holm {adj[v]:.3g})" if len(raw) > 1 else "")
                              for v in variants[1:])
            md.append(line)
        # convergence figure
        fig, ax = plt.subplots(figsize=(6, 4))
        grid = np.arange(0, df["Evaluations"].max() + 1, 10)
        for v in variants:
            curves = []
            for run in g[g[col] == v].Run:
                h = np.array(hmap[(ds, v, run)]["history"])
                curves.append(np.interp(grid, h[:, 0], h[:, 1]))
            ax.plot(grid, np.mean(curves, axis=0), label=str(v))
        ax.set(xlabel="Uygunluk değerlendirmesi", ylabel="En iyi uygunluk (30 koşu ort.)", title=f"{ds}: {title.split(':')[0]}")
        ax.grid(alpha=0.3); ax.legend()
        fname = f"convergence_{key}_{ds}.png"
        fig.tight_layout(); fig.savefig(os.path.join(root, fname), dpi=120); plt.close(fig)
        figs.append(fname)
        md.append(f"\n![{ds} yakınsama](./{fname})\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/protocol_v2")
    root = ap.parse_args().root
    md, figs = ["# Protokol v2 sonuçları (DE/ODE planı)\n"], []
    stage1(root, md)
    for key, col, title in STAGES:
        stage_block(root, key, col, title, md, figs)
    md += ["## Notlar\n",
           "- Varyant seçimi (pick_best.py) yalnızca eğitim tarafındaki ortalama CV Macro-F1 ile yapılıyor. "
           "Aşama 3'te bu kural F1'i kayırır: F2 ve F3 hata dışında başka terimler de optimize ettiği için "
           "eğitim CV Macro-F1'leri doğal olarak daha düşük. Uygunluk fonksiyonları arasında seçim için "
           "eğitim kümesinden ayrılmış bir doğrulama kümesi (iç hold-out) kullanılması önerilir.",
           "- Wine kolay bir veri kümesi: tüm öznitelikleri kullanan sınıflandırıcılar test Macro-F1 ≈ 0.98–1.00 "
           "veriyor. Farkları görmek için daha zor ve yüksek boyutlu veri kümeleri gerekli.\n"]
    open(os.path.join(root, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
