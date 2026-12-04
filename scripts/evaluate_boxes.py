"""Comparação por caixas: DeepForest, TEBAKA e aluno contra a mesma referência.

Uso:
    # 1) Na validação: escolher a escala e o limiar de nota do DeepForest
    python scripts/evaluate_boxes.py "DeepForest e1=previsoes/deepforest_e1" \\
        "DeepForest e0.5=previsoes/deepforest_e0.5" --split val --varrer
    # 2) No teste, uma vez, com o que a validação escolheu
    python scripts/evaluate_boxes.py "DeepForest=previsoes/deepforest_e1" \\
        "Aluno=previsoes/e2_kd_longo_s*_tta" --split test --limiar-score 0.3 \\
        --motivo "comparação externa por caixas"

Cada argumento é "Nome=padrão"; o padrão casa uma ou mais pastas de
previsões (uma por semente). O TEBAKA (--copas) é sempre a primeira linha.
As pastas podem ser de caixas (DeepForest, rsskd/boxes.py) ou de etiquetas
(TEBAKA, aluno, SAM): as etiquetas viram a caixa de cada copa. A referência
do AgML também (rsskd/boxes.py explica o critério).

Para cada método: P, R e F1 por caixas com IoU 0,5, F1 com IoU 0,25 e 0,75,
IoU médio das caixas acertadas e erro de contagem (média ± desvio entre as
sementes), e a diferença de F1 para o TEBAKA por bootstrap pareado nas
imagens (sementes juntas, como em scripts/final_test.py).

--varrer (para a validação) acrescenta uma tabela do F1 de cada pasta de
caixas para vários limiares de nota: é daí que sai o --limiar-score do
teste.

Saídas: saidas/caixas_<divisão>.md e .json. No teste, a execução é anotada
em saidas/registro_teste.csv, como as do final_test.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsskd.boxes import instances_to_boxes, is_box_folder, load_boxes, match_boxes  # noqa: E402
from rsskd.data import DEFAULT_DIR, AgmlTreeCrowns, mask_to_instances  # noqa: E402
from rsskd.paths import MissingFileError, require  # noqa: E402
from rsskd.predictions import PredictionStore, bands_md5  # noqa: E402
from rsskd.stats import COLUMNS, format_ci, metric_from_counts, paired_bootstrap  # noqa: E402

IOU_THRS = (0.5, 0.25, 0.75)                 # o primeiro é o principal
SWEEP = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def parse_methods(items: list[str]) -> list[tuple[str, list[Path]]]:
    out = []
    for it in items:
        name, sep, pattern = it.partition("=")
        if not sep:
            name, pattern = Path(it).name, it
        folders = sorted(Path(p) for p in glob.glob(pattern) if Path(p).is_dir())
        if not folders:
            raise MissingFileError(f"Nenhuma pasta casa com {pattern!r} (método {name}).")
        out.append((name, folders))
    return out


def check_folder(folder: Path, split: str, dataset) -> None:
    """Uma previsão por imagem, e as bandas iguais às do info.json."""
    n = len(dataset)
    have = sorted(int(p.stem) for p in (folder / split).glob("*.*") if p.stem.isdigit())
    if have != list(range(n)):
        raise SystemExit(f"{folder}: {len(have)} previsões em {split}, esperadas {n} "
                         f"(uma por imagem, 0000 a {n - 1:04d}).")
    manifest = PredictionStore(folder).info().get("imagens", {}).get(split)
    if manifest:
        for i in (0, n - 1):
            if manifest[i]["md5_bandas"] != bands_md5(dataset[i].bands):
                raise SystemExit(f"{folder}: imagem {i} diferente da do info.json "
                                 "(ordem trocada ou outro conjunto?).")


def box_rows(folder: Path, split: str, refs: list[np.ndarray], score_thr: float) -> list[dict]:
    """Uma linha por imagem: contagens para cada IoU de IOU_THRS."""
    rows = []
    for i, ref in enumerate(refs):
        pred = load_boxes(folder, split, i, score_thr)
        row = {"indice": i}
        for thr in IOU_THRS:
            m = match_boxes(pred, ref, thr)
            suffix = "" if thr == IOU_THRS[0] else f"_iou{round(thr * 100)}"
            row |= {c + suffix: m[c] for c in COLUMNS}
            if not suffix:
                row["iou_caixa"] = m["iou_caixa"]
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    def counts(suffix=""):
        return np.array([[r[c + suffix] for c in COLUMNS] for r in rows], float)

    c = counts()
    s = {"precisao": float(metric_from_counts(c, "precisao")),
         "revocacao": float(metric_from_counts(c, "revocacao")),
         "f1": float(metric_from_counts(c, "f1")),
         "erro_contagem": float(metric_from_counts(c, "erro_contagem"))}
    for thr in IOU_THRS[1:]:
        s[f"f1_iou{round(thr * 100)}"] = float(metric_from_counts(counts(f"_iou{round(thr * 100)}"),
                                                                  "f1"))
    hits = [r["iou_caixa"] for r in rows if r["tp"]]
    s["iou_caixa"] = float(np.mean(hits)) if hits else 0.0
    return s


def pooled(rows_by_seed: list[list[dict]]) -> list[dict]:
    """Contagens (IoU principal) somadas entre as sementes, imagem a imagem."""
    return [{"indice": per[0]["indice"], **{c: sum(r[c] for r in per) for c in COLUMNS}}
            for per in zip(*rows_by_seed)]


def mean_sd(values: list[float], spec: str) -> str:
    m = format(statistics.mean(values), spec)
    return m if len(values) < 2 else f"{m} ± {format(statistics.stdev(values), spec)}"


COLS = [("precisao", "P", ".2f"), ("revocacao", "R", ".2f"), ("f1", "F1 (IoU 0,5)", ".3f"),
        ("f1_iou25", "F1 (IoU 0,25)", ".3f"), ("f1_iou75", "F1 (IoU 0,75)", ".3f"),
        ("iou_caixa", "IoU caixa", ".2f"), ("erro_contagem", "Erro contagem", ".1f")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("metodos", nargs="+", help='"Nome=padrão das pastas"')
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--pasta", default=str(DEFAULT_DIR), help="conjunto AgML")
    ap.add_argument("--copas", default="data/pseudo/agml", help="copas do TEBAKA")
    ap.add_argument("--limiar-score", type=float, default=0.3,
                    help="nota mínima das caixas de um detector (escolha na validação)")
    ap.add_argument("--varrer", action="store_true",
                    help="F1 das pastas de caixas para vários limiares de nota")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--saida", default="saidas")
    ap.add_argument("--motivo", default="", help="por que o teste foi olhado (registro)")
    args = ap.parse_args(argv)

    ds = AgmlTreeCrowns(args.pasta, split=args.split)
    refs = [instances_to_boxes(mask_to_instances(ds[i].mask)) for i in range(len(ds))]
    methods = [("TEBAKA", [Path(args.copas)])] + parse_methods(args.metodos)

    rows: dict[str, list[list[dict]]] = {}
    sources: dict[str, list[str]] = {}
    sweeps: dict[str, dict[str, float]] = {}
    for name, folders in methods:
        rows[name], sources[name] = [], []
        for folder in folders:
            require(folder, f"a pasta de previsões de {name}")
            check_folder(folder, args.split, ds)
            rows[name].append(box_rows(folder, args.split, refs, args.limiar_score))
            sources[name].append(str(folder))
            if args.varrer and is_box_folder(folder, args.split):
                sweeps[str(folder)] = {f"{t:g}": summarize(box_rows(folder, args.split, refs, t))["f1"]
                                       for t in SWEEP}

    summaries = {n: [summarize(r) for r in rs] for n, rs in rows.items()}
    head = ["Método", "n"] + [h for _, h, _ in COLS]
    lines = [f"Avaliação por caixas em {args.split} ({len(ds)} imagens), contra a referência do "
             f"AgML. Caixas de detector com nota >= {args.limiar_score:g}. "
             "Média ± desvio entre sementes.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n, ss in summaries.items():
        cells = [mean_sd([s[k] for s in ss], spec) for k, _, spec in COLS]
        lines.append(f"| {n} | {len(ss)} | " + " | ".join(cells) + " |")

    comparisons = {}
    if args.bootstrap > 0:
        lines += ["", "Diferença de F1 (IoU 0,5) para o TEBAKA, bootstrap pareado nas imagens "
                      f"({args.bootstrap} sorteios):", "",
                  "| Método | Diferença de F1 [IC 95%] | p |", "|---|---|---|"]
        base = pooled(rows["TEBAKA"])
        for n in rows:
            if n == "TEBAKA":
                continue
            d = paired_bootstrap(pooled(rows[n]), base, "f1", args.bootstrap)
            comparisons[n] = d
            lines.append(f"| {n} | {format_ci(d)} | {d['p']:.3f} |")

    if sweeps:
        ts = [f"{t:g}" for t in SWEEP]
        lines += ["", "F1 (IoU 0,5) por limiar de nota (escolha o limiar e a escala aqui, "
                      "na validação):", "",
                  "| Pasta | " + " | ".join(ts) + " |", "|" + "---|" * (len(ts) + 1)]
        for folder, f1s in sweeps.items():
            best = max(f1s, key=f1s.get)
            cells = [f"**{f1s[t]:.3f}**" if t == best else f"{f1s[t]:.3f}" for t in ts]
            lines.append(f"| {folder} | " + " | ".join(cells) + " |")

    out = Path(args.saida)
    out.mkdir(parents=True, exist_ok=True)
    md = "\n".join(lines) + "\n"
    (out / f"caixas_{args.split}.md").write_text(md, encoding="utf-8")
    (out / f"caixas_{args.split}.json").write_text(json.dumps(
        {"split": args.split, "limiar_score": args.limiar_score, "fontes": sources,
         "resumos": summaries, "diferenca_f1_tebaka": comparisons, "varredura": sweeps},
        indent=2, ensure_ascii=False), encoding="utf-8")
    if args.split == "test":
        from final_test import append_registry     # importa o torch: só no teste

        before = append_registry(out / "registro_teste.csv", [
            datetime.now().isoformat(timespec="seconds"),
            f"caixas, nota >= {args.limiar_score:g}",
            "; ".join(f"{n}: {', '.join(s)}" for n, s in sources.items()), args.motivo])
        if before:
            print(f"Atenção: esta é a avaliação no teste nº {before + 1} "
                  f"(veja {out / 'registro_teste.csv'}).")
    print(md)
    print(f"Tabelas em {out}/caixas_{args.split}.md")
    return summaries, comparisons


if __name__ == "__main__":
    main()
