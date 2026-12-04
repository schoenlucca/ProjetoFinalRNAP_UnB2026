"""Roda o DeepForest pré-treinado no AgML e grava as caixas (comparação externa).

Uso (num ambiente à parte, para não mexer no torch do projeto):
    python -m venv C:\\venvs\\deepforest
    C:\\venvs\\deepforest\\Scripts\\pip install deepforest pyarrow scipy
    C:\\venvs\\deepforest\\Scripts\\python scripts/run_deepforest.py --split val --escala 1
    C:\\venvs\\deepforest\\Scripts\\python scripts/run_deepforest.py --split test --escala 1

O DeepForest (WEINSTEIN et al., 2019; 2020) é uma RetinaNet treinada com
copas rotuladas à mão em imagens RGB do NEON (EUA), a 10 cm por pixel. Aqui
ele é usado **como veio**, sem nenhum treino nos nossos dados: é o "modelo
de prateleira" ao lado do TEBAKA e do aluno.

Entrada: a imagem RGB do AgML (coluna "rgb"; sem ela, as 3 primeiras bandas).
Saída: <saida>/<divisão>/0000.npz com "boxes" (N, 4: xmin, ymin, xmax, ymax,
nas coordenadas da máscara de referência) e "scores", mais um info.json com
a soma de verificação das bandas de cada imagem (a mesma de
rsskd/predictions.py). Guardamos as caixas com nota >= --limiar-score
(baixo, 0,05); o limiar final é escolhido na avaliação
(scripts/evaluate_boxes.py), na validação.

**Escala.** O modelo espera copas do tamanho que elas têm a 10 cm/pixel. Se
a resolução do AgML for outra, as copas parecem maiores ou menores que o
esperado. --escala redimensiona a imagem antes de prever (0,5 = metade, 2 =
o dobro) e as caixas voltam para o tamanho original. A escala também é
escolhida **na validação**, nunca no teste. A pasta padrão leva a escala no
nome: previsoes/deepforest_e1, previsoes/deepforest_e0.5 etc.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsskd.boxes import save_boxes  # noqa: E402
from rsskd.data import DEFAULT_DIR, AgmlTreeCrowns  # noqa: E402
from rsskd.predictions import PredictionStore, split_manifest  # noqa: E402

MODEL = "weecology/deepforest-tree"


def rgb_uint8(sample) -> np.ndarray:
    """(H, W, 3) uint8 da imagem RGB do AgML (ou das 3 primeiras bandas)."""
    img = sample.rgb if sample.rgb is not None else sample.bands[:3].transpose(1, 2, 0)
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1:
        return img
    from PIL import Image

    h, w = img.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))


def to_mask_coords(boxes: np.ndarray, img_shape, mask_shape) -> np.ndarray:
    """Leva caixas da imagem prevista para as coordenadas da máscara."""
    boxes = np.asarray(boxes, float).reshape(-1, 4).copy()
    sx, sy = mask_shape[1] / img_shape[1], mask_shape[0] / img_shape[0]
    boxes[:, [0, 2]] *= sx
    boxes[:, [1, 3]] *= sy
    return boxes


def load_deepforest(model_name: str = MODEL, score_thr: float = 0.05):
    """Função imagem (H, W, 3) uint8 -> (caixas (N, 4), notas (N,))."""
    from deepforest import main as df_main

    model = df_main.deepforest()
    try:
        model.load_model(model_name=model_name)
    except (AttributeError, TypeError):     # versões antigas (< 1.4)
        model.use_release()
    for setter in (lambda: model.config.__setitem__("score_thresh", score_thr),
                   lambda: setattr(model.model, "score_thresh", score_thr)):
        try:
            setter()
        except Exception:                   # cada versão guarda num lugar
            pass

    def predict(img: np.ndarray):
        out = model.predict_image(image=img.astype("float32"))
        if out is None or len(out) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        return (out[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float),
                out["score"].to_numpy(float))

    return predict


def run(dataset, split: str, out: Path, predict, scale: float = 1.0,
        score_thr: float = 0.05, info: dict | None = None) -> int:
    """Prevê cada imagem da divisão e grava as caixas. Devolve o total de caixas."""
    total = 0
    for i in range(len(dataset)):
        s = dataset[i]
        img = resize(rgb_uint8(s), scale)
        boxes, scores = predict(img)
        boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
        keep = scores >= score_thr
        boxes = to_mask_coords(boxes[keep], img.shape, s.mask.shape)
        save_boxes(out / split / f"{i:04d}.npz", boxes, scores[keep])
        total += int(keep.sum())
    store = PredictionStore(out)
    old = store.info()
    images = old.get("imagens", {}) | {split: split_manifest(dataset)}
    store.write_info(**(info or {}), imagens=images)
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--pasta", default=str(DEFAULT_DIR), help="conjunto AgML")
    ap.add_argument("--escala", type=float, default=1.0,
                    help="redimensiona a imagem antes de prever (escolha na validação)")
    ap.add_argument("--modelo", default=MODEL, help="pesos do DeepForest no Hugging Face")
    ap.add_argument("--limiar-score", type=float, default=0.05,
                    help="caixas guardadas (o limiar final vem na avaliação)")
    ap.add_argument("--saida", default=None, help="padrão: previsoes/deepforest_e<escala>")
    args = ap.parse_args(argv)

    out = Path(args.saida or f"previsoes/deepforest_e{args.escala:g}")
    predict = load_deepforest(args.modelo, args.limiar_score)
    info = {"metodo": "DeepForest pré-treinado (sem treino no AgML)", "modelo": args.modelo,
            "escala": args.escala, "limiar_score": args.limiar_score, "tipo": "caixas"}
    for split in args.split:
        ds = AgmlTreeCrowns(args.pasta, split=split)
        n = run(ds, split, out, predict, args.escala, args.limiar_score, info)
        print(f"{split}: {len(ds)} imagens, {n} caixas ({n / max(len(ds), 1):.1f} por imagem) "
              f"em {out}")
    return out


if __name__ == "__main__":
    main()
