"""2. ve 3. hafta tamamlanma ölçütü: bilinen sentetik sahnede hata 1 mm'nin altında.

Sentetik kamerada köşe ve filiz pikselleri gerçek değerlerinden hesaplandığı için ölçüm zinciri
(poz → ışın–düzlem → filiz boyu/kenar mesafesi) hatasız olmalıdır.
"""

import numpy as np
import pytest

from filiz import sentetik as s
from filiz.geometry import GeometriHatasi, cekim_geometrisi, poz_kestir
from filiz.measurement import FilizGozlemi, filiz_dogrultusu, kolonu_olc, numaralandir_sirasi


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


@pytest.mark.parametrize("azimut", [-120, -30, 60])
def test_tek_fotograf_dusey_filizde_mm_alti(azimut):
    kal, kol = _sahne()
    kose, filiz = _projeksiyonlar(kal, kol, azimut)
    poz = poz_kestir(kose, kol.en, kol.boy, kal)
    olc = kolonu_olc([poz], [[FilizGozlemi(tuple(a), tuple(b)) for a, b in filiz]])
    sira = numaralandir_sirasi([f.taban for f in kol.filizler], kol.en, kol.boy)
    for o, i in zip(olc.filizler, sira):
        f = kol.filizler[i]
        if f.egiklik > 0:
            continue
        assert o.boy_mm == pytest.approx(f.boy, abs=1.0)
        assert o.kenar_a_mm == pytest.approx(min(f.x, kol.en - f.x), abs=1.0)
        assert o.kenar_b_mm == pytest.approx(min(f.y, kol.boy - f.y), abs=1.0)


def test_komsu_koselerden_egiklik_tam_olculur():
    kal, kol = _sahne(egim=(0.12, -0.08))
    g1, f1 = _projeksiyonlar(kal, kol, -125)
    g2, f2 = _projeksiyonlar(kal, kol, -35)
    pozlar = [poz_kestir(g, kol.en, kol.boy, kal) for g in (g1, g2)]
    goz = [[FilizGozlemi(tuple(a), tuple(b)) for a, b in f] for f in (f1, f2)]
    olc = kolonu_olc(pozlar, goz)
    egik = kol.filizler[2]
    eslesen = min(olc.filizler, key=lambda o: np.linalg.norm(o.taban_mm[:2] - egik.taban[:2]))
    assert eslesen.egiklik_tam
    assert eslesen.egiklik == pytest.approx(egik.egiklik, abs=0.002)
    assert eslesen.boy_mm == pytest.approx(egik.boy, abs=1.0)
    assert len(olc.filizler) == len(kol.filizler)


def test_filiz_dogrultusu_tek_duzlemde_dusey_izdusumu():
    n = np.array([1.0, 0.0, 0.2])
    n /= np.linalg.norm(n)
    d, tam = filiz_dogrultusu([n])
    assert not tam
    assert abs(d @ n) < 1e-3   # düşey öncel çok küçük bir sapma bırakır
    assert d[2] > 0.9


def test_numaralandirma_k1_kosesinden_baslar():
    yer = s.filiz_yerlesimi(400, 400, 8, 16)
    sira = numaralandir_sirasi([np.array([x, y, 0]) for x, y in yer], 400, 400)
    ilk = yer[sira[0]]
    assert ilk[0] < 100 and ilk[1] < 100
    ikinci = yer[sira[1]]
    assert ikinci[1] < 100 and ikinci[0] > ilk[0]  # K1 → K2 yönünde
