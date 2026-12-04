"""Avaliação por caixas (rsskd/boxes.py)."""

import numpy as np
import pytest

from rsskd.boxes import (box_iou, instances_to_boxes, is_box_folder, load_boxes, match_boxes,
                         save_boxes)
from rsskd.predictions import PredictionStore


def test_caixa_de_cada_copa():
    lab = np.zeros((40, 40), np.int32)
    lab[10:20, 5:15] = 1          # linhas 10..19, colunas 5..14
    lab[30:35, 30:40] = 3         # o 2 não existe: não vira caixa
    np.testing.assert_array_equal(instances_to_boxes(lab), [[5, 10, 15, 20], [30, 30, 40, 35]])
    assert instances_to_boxes(np.zeros((8, 8), np.int32)).shape == (0, 4)


def test_iou_das_caixas():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(box_iou(a, b), [[1.0, 50 / 150, 0.0]])
    assert box_iou(np.zeros((0, 4)), b).shape == (0, 3)


def test_casamento_guloso_e_uma_vez_so():
    ref = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    pred = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]])
    m = match_boxes(pred, ref)
    # As duas primeiras disputam a 1ª da referência: só a melhor acerta.
    assert (m["tp"], m["fp"], m["fn"], m["n_pred"], m["n_ref"]) == (1, 2, 1, 3, 2)
    assert m["iou_caixa"] == pytest.approx(1.0)
    assert match_boxes(pred, ref, iou_thr=0.8)["tp"] == 1
    vazio = match_boxes(np.zeros((0, 4)), ref)
    assert (vazio["tp"], vazio["fn"]) == (0, 2)


def test_le_caixas_e_etiquetas_da_mesma_forma(tmp_path):
    save_boxes(tmp_path / "det" / "test" / "0000.npz",
               [[0, 0, 5, 5], [10, 10, 20, 20]], [0.9, 0.2])
    assert is_box_folder(tmp_path / "det", "test")
    assert len(load_boxes(tmp_path / "det", "test", 0)) == 2
    assert len(load_boxes(tmp_path / "det", "test", 0, score_thr=0.5)) == 1

    lab = np.zeros((32, 32), np.int32)
    lab[2:6, 3:9] = 1
    PredictionStore(tmp_path / "eti").save("test", 0, lab)
    assert not is_box_folder(tmp_path / "eti", "test")
    np.testing.assert_array_equal(load_boxes(tmp_path / "eti", "test", 0), [[3, 2, 9, 6]])
    with pytest.raises(ValueError, match="notas"):
        save_boxes(tmp_path / "x.npz", [[0, 0, 1, 1]], [0.5, 0.6])
