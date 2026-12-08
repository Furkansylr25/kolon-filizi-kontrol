import pytest

from filiz.config import (
    Ayarlar,
    BetonSinifi,
    ConfigHatasi,
    ayarlari_sozlukten_oku,
    ayarlari_yukle,
)

from conftest import ORNEK_YAML


def test_ornek_yaml_dogrulaniyor():
    ayarlar = ayarlari_yukle(ORNEK_YAML)
    assert isinstance(ayarlar, Ayarlar)
    assert ayarlar.kolon.kolon_kodu == "S12"
    assert ayarlar.kolon.beton_sinifi is BetonSinifi.C25
    assert ayarlar.kurallar.hata_payi_boy.deger == 25
    assert ayarlar.cekim.yatay_uzaklik_m.icinde_mi(3.0)
    assert not ayarlar.cekim.yatay_uzaklik_m.icinde_mi(4.8)


def test_dosya_yoksa_anlasilir_hata(tmp_path):
    with pytest.raises(ConfigHatasi, match="bulunamadı"):
        ayarlari_yukle(tmp_path / "yok.yaml")


def test_bozuk_yaml(tmp_path):
    dosya = tmp_path / "bozuk.yaml"
    dosya.write_text("kolon: [acik liste", encoding="utf-8")
    with pytest.raises(ConfigHatasi, match="YAML okunamadı"):
        ayarlari_yukle(dosya)


def test_en_ust_duzey_sozluk_olmali():
    with pytest.raises(ConfigHatasi, match="en üst düzeyi"):
        ayarlari_sozlukten_oku(["liste"])


def test_bilinmeyen_anahtar_reddedilir(ornek_sozluk):
    ornek_sozluk["kolon"]["filiz_cap_mm"] = 16  # yazım hatası
    with pytest.raises(ConfigHatasi, match="filiz_cap_mm"):
        ayarlari_sozlukten_oku(ornek_sozluk)


def test_eksik_alan_reddedilir(ornek_sozluk):
    del ornek_sozluk["kolon"]["hn_mm"]
    with pytest.raises(ConfigHatasi, match="kolon.hn_mm"):
        ayarlari_sozlukten_oku(ornek_sozluk)


@pytest.mark.parametrize(
    "alan, deger",
    [
        ("en_mm", 150),        # 200 mm'den küçük kolon
        ("boy_mm", 1200),      # 1000 mm'den büyük
        ("filiz_adedi", 3),    # dikdörtgen kolonda en az 4
        ("filiz_capi_mm", 15), # standart çap değil
        ("etriye_capi_mm", 20),
        ("paspayi_mm", 5),
        ("hn_mm", 1000),
        ("doseme_mesafesi_mm", -10),
        ("eleman_konumu", "orta"),
        ("beton_sinifi", "C24"),
        ("celik_sinifi", "B420"),
        ("kolon_kodu", "S 12"),
    ],
)
def test_gecersiz_kolon_degerleri(ornek_sozluk, alan, deger):
    ornek_sozluk["kolon"][alan] = deger
    with pytest.raises(ConfigHatasi):
        ayarlari_sozlukten_oku(ornek_sozluk)


def test_dusuk_beton_sinifi_semada_kabul_edilir(ornek_sozluk):
    # Uygunluk kararı rules modülünündür; şema C20'yi kaydedebilmeli.
    ornek_sozluk["kolon"]["beton_sinifi"] = "C20"
    assert ayarlari_sozlukten_oku(ornek_sozluk).kolon.beton_sinifi is BetonSinifi.C20


def test_paspayi_etriye_filiz_kolona_sigmali(ornek_sozluk):
    k = ornek_sozluk["kolon"]
    k.update(en_mm=200, boy_mm=200, paspayi_mm=60, etriye_capi_mm=16, filiz_capi_mm=28)
    with pytest.raises(ConfigHatasi, match="sığmıyor"):
        ayarlari_sozlukten_oku(ornek_sozluk)


def test_aralik_sirasi_ters_olamaz(ornek_sozluk):
    ornek_sozluk["cekim"]["yatay_uzaklik_m"] = {"en_az": 4, "en_cok": 2}
    with pytest.raises(ConfigHatasi, match="en_az"):
        ayarlari_sozlukten_oku(ornek_sozluk)


def test_egiklik_orani_sinirlari(ornek_sozluk):
    ornek_sozluk["kurallar"]["egiklik_siniri"]["deger"] = 167  # mm yazılmış, oran değil
    with pytest.raises(ConfigHatasi, match="egiklik_siniri"):
        ayarlari_sozlukten_oku(ornek_sozluk)


def test_kural_kaynagi_bos_olamaz(ornek_sozluk):
    ornek_sozluk["kurallar"]["en_kucuk_bindirme"]["kaynak"] = ""
    with pytest.raises(ConfigHatasi, match="kaynak"):
        ayarlari_sozlukten_oku(ornek_sozluk)


def test_ayarlar_degistirilemez():
    ayarlar = ayarlari_yukle(ORNEK_YAML)
    with pytest.raises(Exception):
        ayarlar.kolon.en_mm = 500  # type: ignore[misc]
