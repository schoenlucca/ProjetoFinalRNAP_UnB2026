"""Avaliação por caixas: para comparar com detectores que não fazem máscaras.

O DeepForest (WEINSTEIN et al., 2019; 2020), o detector de copas pré-treinado
mais usado em sensoriamento remoto, devolve só **caixas** (xmin, ymin, xmax,
ymax), não o contorno da copa. Para pô-lo na mesma tabela que o TEBAKA e o
aluno, todos são medidos no nível das caixas:

  - cada copa de uma imagem de etiquetas (0 = fundo, 1..N = copas) vira a
    caixa que a envolve (`instances_to_boxes`);
  - previsão e referência são casadas pelo IoU das caixas, com o mesmo
    critério de rsskd.data.match_instances: maiores IoU primeiro, cada copa
    da referência casada uma vez só (`match_boxes`).

O F1 por caixas é mais tolerante que o por máscaras (uma caixa ignora o
desenho do contorno). Por isso ele só serve para comparar métodos entre si,
na mesma tabela; não se compara com o F1 por máscaras.

Coordenadas em pixels, com a borda direita/inferior exclusiva (como as fatias
do numpy): uma copa nas colunas 10..19 tem xmin = 10 e xmax = 20.

As previsões de caixas ficam no mesmo formato de pasta de rsskd/predictions.py
(<pasta>/<divisão>/0000.npz, com info.json), mas o .npz guarda "boxes" (N, 4)
e "scores" (N,) em vez de "instances". `load_boxes` lê os dois tipos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BOX_KEYS = ("boxes", "scores")


def instances_to_boxes(labels: np.ndarray) -> np.ndarray:
    """(N, 4) float: a caixa (xmin, ymin, xmax, ymax) de cada copa 1..N."""
    from scipy import ndimage as ndi

    out = []
    for sl in ndi.find_objects(np.asarray(labels, np.int64)):
        if sl is not None:                  # números sem copa (buracos) somem
            ys, xs = sl
            out.append([xs.start, ys.start, xs.stop, ys.stop])
    return np.asarray(out, float).reshape(-1, 4)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matriz (len(a), len(b)) de IoU entre caixas (xmin, ymin, xmax, ymax)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match_boxes(pred: np.ndarray, ref: np.ndarray, iou_thr: float = 0.5) -> dict:
    """Casa caixas previstas com as da referência (IoU >= iou_thr), gulosamente.

    Devolve tp, fp, fn, n_pred, n_ref e o IoU médio dos acertos (iou_caixa),
    as mesmas contagens que rsskd.stats usa no bootstrap.
    """
    pred = np.asarray(pred, float).reshape(-1, 4)
    ref = np.asarray(ref, float).reshape(-1, 4)
    ious = box_iou(pred, ref)
    tp, matched, used_p, used_r = 0, [], set(), set()
    for a, b in sorted(np.argwhere(ious >= iou_thr).tolist(), key=lambda ab: -ious[ab[0], ab[1]]):
        if a in used_p or b in used_r:
            continue
        used_p.add(a)
        used_r.add(b)
        tp += 1
        matched.append(ious[a, b])
    return {"tp": tp, "fp": len(pred) - tp, "fn": len(ref) - tp, "n_pred": len(pred),
            "n_ref": len(ref), "iou_caixa": float(np.mean(matched)) if matched else 0.0}


def save_boxes(path: str | Path, boxes: np.ndarray, scores: np.ndarray) -> None:
    """Grava as caixas de uma imagem (.npz com "boxes" e "scores")."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    scores = np.asarray(scores, np.float32).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError(f"{len(boxes)} caixas e {len(scores)} notas.")
    np.savez_compressed(path, boxes=boxes, scores=scores)


def load_boxes(folder: str | Path, split: str, index: int,
               score_thr: float = 0.0) -> np.ndarray:
    """Caixas de uma imagem numa pasta de previsões, de qualquer tipo:

      - .npz com "boxes" (um detector, como o DeepForest): as caixas com
        nota >= score_thr;
      - imagem de etiquetas (TEBAKA, aluno, SAM): a caixa de cada copa.
    """
    from .predictions import PredictionStore

    npz = Path(folder) / split / f"{index:04d}.npz"
    if npz.exists():
        with np.load(npz) as f:
            if "boxes" in f:
                boxes, scores = f["boxes"].astype(float), f["scores"].astype(float)
                return boxes[scores >= score_thr]
    return instances_to_boxes(PredictionStore(folder).load(split, index))


def is_box_folder(folder: str | Path, split: str) -> bool:
    """A pasta guarda caixas (e não imagens de etiquetas)?"""
    files = sorted((Path(folder) / split).glob("*.npz"))
    if not files:
        return False
    with np.load(files[0]) as f:
        return "boxes" in f
