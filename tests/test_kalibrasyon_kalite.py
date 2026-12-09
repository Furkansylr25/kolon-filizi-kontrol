"""Kalibrasyon (2. hafta) ve görüntü/çekim kalitesi (4. hafta)."""

import cv2
import numpy as np
import pytest

from filiz import sentetik as s
from filiz.calibration import Kalibrasyon, KalibrasyonHatasi, kalibre_et, odak_35mm_den_K, yaklasik_kalibrasyon
from filiz.config import ayarlari_sozlukten_oku
from filiz.geometry import poz_kestir
from filiz.quality import cekim_kontrolu, goruntu_kalitesi, keskinlik


@pytest.fixture(scope="module")
def kamera():
    return s.telefon_kamerasi(1200, 1600)


def test_dama_tahtasi_kalibrasyonu_gercek_degeri_bulur(kamera, tmp_path):
    fotolar = s.dama_fotograflari(kamera, adet=8, tohum=3)
    k, rapor = kalibre_et(fotolar)
    assert sum(r.bulundu for r in rapor) >= 6
    assert k.rms_piksel < 0.5
    assert k.fx == pytest.approx(kamera.fx, rel=0.01)
    assert k.K[0, 2] == pytest.approx(kamera.K[0, 2], abs=6)
    k.kaydet(tmp_path / "k.json")
    k2 = Kalibrasyon.yukle(tmp_path / "k.json")
    assert np.allclose(k2.K, k.K)


def test_az_fotografla_kalibrasyon_reddedilir(kamera):
    with pytest.raises(KalibrasyonHatasi):
        kalibre_et(s.dama_fotograflari(kamera, adet=3, tohum=1))


def test_dondurulmus_kalibrasyon_ayni_isini_verir(kamera):
    d = kamera.dondurulmus()
    assert (d.genislik, d.yukseklik) == (kamera.yukseklik, kamera.genislik)
    # (x, y) noktası saat yönünde 90° dönünce (H − 1 − y, x) olur; normalize koordinat da tutmalı.
    p = np.array([[[300.0, 500.0]]])
    q = np.array([[[kamera.yukseklik - 1 - 500.0, 300.0]]])
    n1 = cv2.undistortPoints(p, kamera.K, kamera.bozulma).ravel()
    n2 = cv2.undistortPoints(q, d.K, d.bozulma).ravel()
    assert n2 == pytest.approx([-n1[1], n1[0]], abs=1e-4)


def test_cozunurluk_uyumsuzlugu(kamera):
    with pytest.raises(KalibrasyonHatasi):
        kamera.cozunurluge_uyarla(1000, 1600)


def test_yaklasik_kalibrasyon():
    k = yaklasik_kalibrasyon(3000, 4000)
    assert k.kaynak == "yaklasik"
    assert k.fx == pytest.approx(odak_35mm_den_K(3000, 4000, 26)[0, 0])
    assert k.odak_goreli_sapma > 0.05


def test_bulaniklik_yakalanir():
    rng = np.random.default_rng(0)
    img = (rng.random((1600, 1200)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    bulanik = cv2.GaussianBlur(img, (0, 0), 8)
    assert keskinlik(img) > 10 * keskinlik(bulanik)


def test_kucuk_fotograf_reddedilir(ornek_sozluk):
    ay = ayarlari_sozlukten_oku(ornek_sozluk)
    img = np.zeros((800, 600, 3), np.uint8)
    q = goruntu_kalitesi(img, None, ay.cekim)
    assert not q.gecti
    assert any("WhatsApp" in m for m in q.mesajlar)


def _kolon_fotografi(kamera, yatay, yuk):
    yer = s.filiz_yerlesimi(400, 400, 8, 16)
    kol = s.SentetikKolon("Q", 400, 400, [s.SentetikFiliz(x, y, 1500) for x, y in yer])
    return s.kolon_fotografi(kol, kamera, yatay, yuk, -120, tohum=1)


def test_uzak_cekim_yaklasin_mesajiyla_reddedilir(ornek_sozluk):
    ay = ayarlari_sozlukten_oku(ornek_sozluk)
    kam = s.telefon_kamerasi(1500, 2000)
    f = _kolon_fotografi(kam, 5.5, 1.2)
    poz = poz_kestir(f.koseler_px, 400, 400, kam)
    q = cekim_kontrolu(f.goruntu, poz, 16, ay.cekim)
    assert not q.gecti
    assert any("yaklaşıp" in m for m in q.mesajlar)


def test_uygun_cekim_gecer(ornek_sozluk):
    ay = ayarlari_sozlukten_oku(ornek_sozluk)
    kam = s.telefon_kamerasi(3000, 4000)
    f = _kolon_fotografi(kam, 2.7, 1.3)
    poz = poz_kestir(f.koseler_px, 400, 400, kam)
    q = cekim_kontrolu(f.goruntu, poz, 16, ay.cekim)
    assert q.gecti, q.mesajlar
