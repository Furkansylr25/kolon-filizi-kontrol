"""Kural modülü: rapor 5.2'deki örnek hesap ve üç durumlu karar (S2)."""

import pytest

from filiz.config import ayarlari_sozlukten_oku
from filiz.rules import (Karar, alt_sinir_karari, en_kotu, filiz_karari, gerekli_filiz_boyu, gerekli_paspayi,
                         kolon_kontrolleri, ust_sinir_karari)


@pytest.fixture
def ayarlar(ornek_sozluk):
    return ayarlari_sozlukten_oku(ornek_sozluk)


def test_rapor_ornek_hesabi(ayarlar):
    gb = gerekli_filiz_boyu(ayarlar)
    assert gb.fctd_mpa == pytest.approx(1.2)
    assert gb.lb_mm == pytest.approx(584, abs=1)
    assert gb.gerekli_boy_mm == pytest.approx(1484, abs=1)


@pytest.mark.parametrize("olcum, beklenen", [(1600, Karar.UYGUN), (1495, Karar.SUPHELI), (1300, Karar.UYGUN_DEGIL)])
def test_soru2_ornekleri(olcum, beklenen):
    assert alt_sinir_karari(olcum, 25, 1484) is beklenen


def test_ust_sinir():
    assert ust_sinir_karari(0.10, 0.03, 1 / 6) is Karar.UYGUN
    assert ust_sinir_karari(0.15, 0.03, 1 / 6) is Karar.SUPHELI
    assert ust_sinir_karari(0.25, 0.03, 1 / 6) is Karar.UYGUN_DEGIL


def test_turkce_buyuk_etiket():
    assert Karar.UYGUN_DEGIL.buyuk_etiket == "UYGUN DEĞİL"
    assert Karar.SUPHELI.buyuk_etiket == "ŞÜPHELİ"


def test_en_kotu_karar():
    assert en_kotu([Karar.UYGUN, Karar.SUPHELI, Karar.UYGUN]) is Karar.SUPHELI
    assert en_kotu([Karar.UYGUN, Karar.UYGUN_DEGIL, Karar.SUPHELI]) is Karar.UYGUN_DEGIL


def test_paspayi_proje_daha_sikiysa_proje(ornek_sozluk):
    ornek_sozluk["kolon"]["paspayi_mm"] = 40
    assert gerekli_paspayi(ayarlari_sozlukten_oku(ornek_sozluk)) == 40


def test_filiz_karari_net_paspayi(ayarlar):
    # kenar 30 mm → net = 30 − 8 − 10 = 12 mm < 25 mm
    k = filiz_karari(ayarlar, 1, 1600, 30, 200, 0.01, boy_hata_payi=25, kenar_hata_payi=5)
    assert k.net_paspayi_mm == pytest.approx(12)
    assert k.paspayi_karari is Karar.UYGUN_DEGIL
    assert k.karar is Karar.UYGUN_DEGIL


def test_egiklik_olculemeyen_filiz_uygun_sayilmaz(ayarlar):
    k = filiz_karari(ayarlar, 1, 1600, 50, 50, None, boy_hata_payi=25, kenar_hata_payi=5)
    assert k.egiklik_karari is Karar.OLCULEMEDI
    assert k.boy_karari is Karar.UYGUN and k.paspayi_karari is Karar.UYGUN
    assert k.karar is Karar.SUPHELI
    k = filiz_karari(ayarlar, 1, 1600, 50, 50, 0.05, boy_hata_payi=25, kenar_hata_payi=5, egiklik_tam=False)
    assert k.karar is Karar.SUPHELI


def test_egiklik_olculemese_de_kisa_filiz_uygun_degil(ayarlar):
    k = filiz_karari(ayarlar, 1, 1200, 50, 50, None, boy_hata_payi=25, kenar_hata_payi=5)
    assert k.karar is Karar.UYGUN_DEGIL


def test_kismi_egiklik_siniri_asarsa_uygun_degil(ayarlar):
    k = filiz_karari(ayarlar, 1, 1600, 50, 50, 0.3, boy_hata_payi=25, kenar_hata_payi=5, egiklik_tam=False)
    assert k.egiklik_karari is Karar.UYGUN_DEGIL


def test_kolon_kontrolleri(ornek_sozluk):
    ornek_sozluk["kolon"]["beton_sinifi"] = "C20"
    ay = ayarlari_sozlukten_oku(ornek_sozluk)
    kk = {k.ad: k.karar for k in kolon_kontrolleri(ay, 7)}
    assert kk["Beton sınıfı"] is Karar.UYGUN_DEGIL
    assert kk["Filiz sayısı"] is Karar.UYGUN_DEGIL
    assert kk["Donatı sınıfı"] is Karar.UYGUN
