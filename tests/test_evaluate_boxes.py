"""Comparação por caixas (scripts/evaluate_boxes.py)."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


@pytest.fixture()
def cenario(tmp_path):
    """AgML falso (2 imagens de validação), o TEBAKA com as copas certas, um
    aluno com uma copa só e um detector com caixas certas e uma ruim."""
    from test_data import _fake_row

    from rsskd.boxes import instances_to_boxes, save_boxes
    from rsskd.data import AgmlTreeCrowns, mask_to_instances
    from rsskd.predictions import PredictionStore, split_manifest

    dados = tmp_path / "dados"
    dados.mkdir()
    pd.DataFrame([_fake_row(i, "val") for i in range(2)]).to_parquet(dados / "t.parquet")
    ds = AgmlTreeCrowns(dados, split="val")
    tebaka, aluno = PredictionStore(tmp_path / "tebaka"), PredictionStore(tmp_path / "aluno_s0")
    for i in range(2):
        lab = mask_to_instances(ds[i].mask)
        tebaka.save("val", i, lab)
        aluno.save("val", i, np.where(lab == 1, 1, 0).astype(np.int32))
        boxes = instances_to_boxes(lab)
        save_boxes(tmp_path / "det" / "val" / f"{i:04d}.npz",
                   np.vstack([boxes, [[0, 0, 3, 3]]]), [0.9] * len(boxes) + [0.1])
    PredictionStore(tmp_path / "det").write_info(imagens={"val": split_manifest(ds)})
    return dados, tmp_path


def test_tabela_por_caixas(cenario):
    from evaluate_boxes import main

    dados, tmp = cenario
    comum = ["--split", "val", "--pasta", str(dados), "--copas", str(tmp / "tebaka"),
             "--saida", str(tmp / "saidas"), "--bootstrap", "200"]
    resumos, comp = main([f"Det={tmp / 'det'}", f"Aluno={tmp / 'aluno_s*'}", "--varrer"] + comum)
    assert list(resumos) == ["TEBAKA", "Det", "Aluno"]
    assert resumos["TEBAKA"][0]["f1"] == pytest.approx(1.0)
    assert resumos["Det"][0]["precisao"] == pytest.approx(1.0)    # a caixa ruim (0,1) fica de fora
    assert resumos["Aluno"][0]["revocacao"] == pytest.approx(0.5)
    md = (tmp / "saidas" / "caixas_val.md").read_text(encoding="utf-8")
    assert "por limiar de nota" in md and "| 0.800 | 0.800 | **1.000** |" in md  # com 0,05 ela entra
    assert set(comp) == {"Det", "Aluno"}
    assert not (tmp / "saidas" / "registro_teste.csv").exists()


def test_pasta_incompleta_e_recusada(cenario):
    from evaluate_boxes import main

    dados, tmp = cenario
    (tmp / "det" / "val" / "0001.npz").unlink()
    with pytest.raises(SystemExit):
        main([f"Det={tmp / 'det'}", "--split", "val", "--pasta", str(dados),
              "--copas", str(tmp / "tebaka"), "--saida", str(tmp / "s"), "--bootstrap", "0"])
