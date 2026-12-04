"""DeepForest no AgML (scripts/run_deepforest.py), com um detector falso:
o teste não precisa do pacote deepforest nem de internet."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


@pytest.fixture()
def pasta(tmp_path):
    from test_data import _fake_row

    rows = [_fake_row(i, s) for i, s in enumerate(["train", "val", "val", "test"])]
    pd.DataFrame(rows).to_parquet(tmp_path / "train-00000.parquet")
    return tmp_path


def test_caixas_voltam_para_a_escala_da_mascara(pasta, tmp_path):
    from run_deepforest import run

    from rsskd.boxes import is_box_folder, load_boxes
    from rsskd.data import AgmlTreeCrowns
    from rsskd.predictions import PredictionStore

    vistos = []

    def detector(img):
        vistos.append(img.shape)
        h, w = img.shape[:2]
        # uma caixa boa (metade da imagem) e uma fraca
        return np.array([[0, 0, w / 2, h / 2], [0, 0, 4, 4]]), np.array([0.9, 0.01])

    ds = AgmlTreeCrowns(pasta, split="val")
    n = run(ds, "val", tmp_path / "df", detector, scale=2.0, score_thr=0.05,
            info={"modelo": "falso"})
    assert n == 2 and vistos == [(128, 128, 3)] * 2          # 64 px * 2
    assert is_box_folder(tmp_path / "df", "val")
    np.testing.assert_allclose(load_boxes(tmp_path / "df", "val", 1), [[0, 0, 32, 32]])
    info = PredictionStore(tmp_path / "df").info()
    assert info["modelo"] == "falso" and len(info["imagens"]["val"]) == 2
    # Rodar outra divisão na mesma pasta mantém a lista da primeira.
    run(AgmlTreeCrowns(pasta, split="test"), "test", tmp_path / "df", detector)
    assert set(PredictionStore(tmp_path / "df").info()["imagens"]) == {"val", "test"}


def test_rgb_sem_coluna_usa_as_bandas():
    from types import SimpleNamespace

    from run_deepforest import rgb_uint8

    s = SimpleNamespace(rgb=None, bands=np.arange(5 * 4 * 4, dtype=np.uint8).reshape(5, 4, 4))
    img = rgb_uint8(s)
    assert img.shape == (4, 4, 3) and img[0, 0].tolist() == [0, 16, 32]
