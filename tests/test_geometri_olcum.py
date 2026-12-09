"""2. hafta tamamlanma ölçütü: bilinen sentetik sahnede kamera pozu hatasız bulunur.

Sentetik kamerada köşe pikselleri gerçek değerlerinden hesaplandığı için poz (solvePnP)
kamera konumunu tam olarak vermelidir.
"""

import numpy as np
import pytest

from filiz import sentetik as s
from filiz.geometry import GeometriHatasi, cekim_geometrisi, poz_kestir


def _sahne(egim=(0.0, 0.0), en=400.0, boy=400.0, adet=8):
    kal = s.telefon_kamerasi(1500, 2000)
    yer = s.filiz_yerlesimi(en, boy, adet, 16)
    fl = [s.SentetikFiliz(x, y, 1450 + 25 * i, egim[0] if i == 2 else 0, egim[1] if i == 2 else 0) for i, (x, y) in enumerate(yer)]
    kol = s.SentetikKolon("T", en, boy, fl)
    return kal, kol


def _projeksiyonlar(kal, kol, azimut, yatay=2.7, yuk=1.3):
    M = np.array([kol.en / 2, kol.boy / 2, 0])
    a = np.radians(azimut)
    C = M + np.array([yatay * 1000 * np.cos(a), yatay * 1000 * np.sin(a), yuk * 1000])
    rvec, tvec = s.bak(C, M + np.array([0, 0, 550]))
    kose = s.projekte(np.array([[0, 0, 0], [kol.en, 0, 0], [kol.en, kol.boy, 0], [0, kol.boy, 0]], float), rvec, tvec, kal)
    filiz = [s.projekte(np.array([f.taban, f.uc]), rvec, tvec, kal) for f in kol.filizler]
    return kose, filiz


def test_poz_kamera_konumunu_bulur():
    kal, kol = _sahne()
    kose, _ = _projeksiyonlar(kal, kol, -120, 2.5, 1.2)
    poz = poz_kestir(kose, kol.en, kol.boy, kal)
    g = cekim_geometrisi(poz)
    assert g.yatay_uzaklik_m == pytest.approx(2.5, abs=1e-6)
    assert g.kamera_yuksekligi_m == pytest.approx(1.2, abs=1e-6)
    assert poz.yeniden_izdusum_px < 1e-6


def test_kose_sirasi_ters_verilse_de_kamera_ustte():
    kal, kol = _sahne()
    kose, _ = _projeksiyonlar(kal, kol, -120)
    poz = poz_kestir(kose[::-1].copy(), kol.boy, kol.en, kal)
    assert poz.kamera_merkezi[2] > 0
    assert cekim_geometrisi(poz).kamera_yuksekligi_m == pytest.approx(1.3, abs=1e-6)


def test_kendini_kesen_dortgen_reddedilir():
    kal, kol = _sahne()
    kose, _ = _projeksiyonlar(kal, kol, -120)
    with pytest.raises(GeometriHatasi):
        poz_kestir(kose[[0, 2, 1, 3]], kol.en, kol.boy, kal)
