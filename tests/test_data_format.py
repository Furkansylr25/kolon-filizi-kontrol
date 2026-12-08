import pytest

from filiz.data_format import (
    SUTUNLAR,
    VeriHatasi,
    bos_sablon_yaz,
    kolon_bazli_ayir,
    metre_csv_metninden_oku,
    metre_csv_oku,
)

from conftest import FIXTURES

BASLIK = ";".join(SUTUNLAR)


def _csv(*satirlar: str) -> str:
    return "\n".join((BASLIK, *satirlar)) + "\n"


def test_ornek_csv_okunuyor():
    kayitlar = metre_csv_oku(FIXTURES / "ornek_metre.csv")
    assert len(kayitlar) == 3
    ilk = kayitlar[0]
    assert ilk.kolon == "S12"
    assert ilk.fotograflar == ("S12_foto1", "S12_foto2")
    assert ilk.boy_metre_tekrar_mm == 1387
    assert ilk.not_ == "Örnek satır"
    assert kayitlar[1].boy_metre_mm == 1392.5          # ondalık virgül
    assert kayitlar[1].boy_metre_tekrar_mm is None     # boş hücre


def test_virgul_ayracli_ve_bomlu_csv():
    metin = "﻿" + ",".join(SUTUNLAR) + "\nS1,250,250,S1_foto1,1,12,1200,,30,31,,\n"
    kayitlar = metre_csv_metninden_oku(metin)
    assert kayitlar[0].cap_mm == 12


def test_bos_satirlar_atlanir():
    metin = _csv("S1;250;250;S1_foto1;1;12;1200;;30;31;;", ";;;;;;;;;;;")
    assert len(metre_csv_metninden_oku(metin)) == 1


def test_eksik_sutun():
    with pytest.raises(VeriHatasi, match="eksik sütun: boy_metre_mm"):
        metre_csv_metninden_oku(BASLIK.replace(";boy_metre_mm", "") + "\n")


def test_tanınmayan_sutun():
    with pytest.raises(VeriHatasi, match="tanınmayan sütun: boy"):
        metre_csv_metninden_oku(BASLIK + ";boy\n")


def test_bos_dosya():
    with pytest.raises(VeriHatasi, match="boş"):
        metre_csv_metninden_oku("")


def test_sadece_baslik():
    with pytest.raises(VeriHatasi, match="hiç ölçüm satırı yok"):
        metre_csv_metninden_oku(_csv())


def test_tum_hatalar_birlikte_raporlanir():
    metin = _csv(
        "S1;250;250;S1_foto1;1;15;1200;;30;31;;",   # 15 mm standart çap değil
        "S1;250;250;;2;12;abc;;30;31;;",            # fotoğraf yok, boy sayı değil
    )
    with pytest.raises(VeriHatasi) as hata:
        metre_csv_metninden_oku(metin)
    mesaj = str(hata.value)
    assert "satır 2, cap_mm" in mesaj
    assert "satır 3, fotograflar" in mesaj
    assert "satır 3, boy_metre_mm" in mesaj


def test_ayni_filiz_iki_kez_yazilamaz():
    metin = _csv("S1;250;250;S1_foto1;1;12;1200;;30;31;;", "S1;250;250;S1_foto1;1;12;1210;;30;31;;")
    with pytest.raises(VeriHatasi, match="filiz 1 birden fazla"):
        metre_csv_metninden_oku(metin)


def test_kolon_olcusu_tutarli_olmali():
    metin = _csv("S1;250;250;S1_foto1;1;12;1200;;30;31;;", "S1;255;250;S1_foto1;2;12;1210;;30;31;;")
    with pytest.raises(VeriHatasi, match="ölçüsü satırlar arasında farklı"):
        metre_csv_metninden_oku(metin)


def test_fazla_hucre():
    with pytest.raises(VeriHatasi, match="fazla hücre"):
        metre_csv_metninden_oku(_csv("S1;250;250;S1_foto1;1;12;1200;;30;31;;;fazla"))


def test_dosya_yok(tmp_path):
    with pytest.raises(VeriHatasi, match="bulunamadı"):
        metre_csv_oku(tmp_path / "yok.csv")


def test_utf8_olmayan_dosya(tmp_path):
    dosya = tmp_path / "ansi.csv"
    dosya.write_bytes((BASLIK + "\nS1;250;250;S1_foto1;1;12;1200;;30;31;Güneşli;\n").encode("cp1254"))
    with pytest.raises(VeriHatasi, match="CSV UTF-8"):
        metre_csv_oku(dosya)


def test_bos_sablon(tmp_path):
    dosya = tmp_path / "sablon.csv"
    bos_sablon_yaz(dosya)
    assert dosya.read_text(encoding="utf-8-sig").strip() == BASLIK


def test_kolon_bazli_ayirma():
    kolonlar = [f"S{i}" for i in range(1, 31)]
    ayrim = kolon_bazli_ayir(kolonlar + kolonlar)  # tekrarlar tek sayılır
    assert len(ayrim.ayar) == 9 and len(ayrim.test) == 21
    assert not set(ayrim.ayar) & set(ayrim.test)
    assert set(ayrim.ayar) | set(ayrim.test) == set(kolonlar)
    assert kolon_bazli_ayir(kolonlar) == ayrim  # her seferinde aynı


def test_kolon_bazli_ayirma_kucuk_kume():
    ayrim = kolon_bazli_ayir(["S1", "S2"])
    assert len(ayrim.ayar) == 1 and len(ayrim.test) == 1
    with pytest.raises(ValueError):
        kolon_bazli_ayir(["S1"])
    with pytest.raises(ValueError):
        kolon_bazli_ayir(["S1", "S2"], ayar_orani=1.5)
