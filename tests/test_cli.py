from filiz.__main__ import main

from conftest import FIXTURES, ORNEK_YAML


def test_config_dogrula_basarili(capsys):
    assert main(["config-dogrula", str(ORNEK_YAML)]) == 0
    assert "Geçerli" in capsys.readouterr().out


def test_config_dogrula_hatali(tmp_path, capsys):
    dosya = tmp_path / "hatali.yaml"
    dosya.write_text("kolon: {}\n", encoding="utf-8")
    assert main(["config-dogrula", str(dosya)]) == 1
    assert "HATA" in capsys.readouterr().err


def test_csv_dogrula(capsys):
    assert main(["csv-dogrula", str(FIXTURES / "ornek_metre.csv")]) == 0
    assert "3 filiz, 2 kolon, 1 filizde" in capsys.readouterr().out


def test_csv_sablon_ve_bos_sablon_reddedilir(tmp_path, capsys):
    dosya = tmp_path / "sablon.csv"
    assert main(["csv-sablon", str(dosya)]) == 0
    assert main(["csv-dogrula", str(dosya)]) == 1  # başlık var, ölçüm yok
    assert "hiç ölçüm satırı yok" in capsys.readouterr().err
