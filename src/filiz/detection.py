"""Otomatik filiz tespiti (detection modülü, 4. hafta). Yapay zekâ kullanılmaz.

Bu ilk sürümde 1–3. adımlar (arama alanı, ön işleme, çizgi bulma) vardır; elemeler ve
taban/uç bulma ``filizleri_bul`` ile eklenecek.

Adımlar
-------
1. **Arama alanı:** Kamera pozu bilindiği için kolon üst yüzeyi ve üzerindeki filiz hacmi
   (yükseklik ``arama_yuksekligi_mm``) fotoğrafa izdüşürülür; yalnızca bu bölgede aranır.
2. **Ön işleme:** CLAHE [7] ile yerel kontrast artırılır, Canny [4] ile kenarlar bulunur.
3. **Çizgi bulma:** Olasılıksal Hough dönüşümü [6] ile düz çizgi parçaları çıkarılır.
4. **Doğrultu filtresi:** Düşey bir filizin görüntüsü, düşey doğruların kaçış noktasından geçer.
   Bu doğrultudan sapan çizgiler (iskele, kalıp, bina çizgileri) elenir.
5. **Çizgi birleştirme:** Aynı filizin iki kenarı ve kesik parçaları, kaçış noktası etrafındaki
   açıya göre gruplanır; grubun orta çizgisi filizin eksenidir.
6. **Taban ve uç:** Eksen üzerindeki en alt kenar noktası taban, en üst nokta uçtur. Taban
   ışını kolon üst düzlemini kolonun içinde kesmeli ve kolon kenarından en az birkaç mm içeride
   olmalıdır; aksi halde çizgi arka plana aittir.

Sonuç kullanıcıya gösterilir; yanlış, eksik veya fazla filizler arayüzden düzeltilir.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from filiz.geometry import Poz


@dataclass(frozen=True)
class TespitAyarlari:
    """Otomatik filiz tespitinin ayarları (mm cinsinden sınırlar ve görüntü işleme eşikleri)."""
    arama_yuksekligi_mm: float = 2500.0
    aci_toleransi_derece: float = 8.0
    en_kucuk_parca_mm: float = 120.0     # Hough parçalarının en kısa boyu (mm karşılığı)
    en_kucuk_filiz_boyu_mm: float = 250.0
    kenardan_en_az_mm: float = 12.0      # filiz ekseni kolon kenarına bundan yakın olamaz
    tabandan_en_cok_bosluk_mm: float = 220.0  # parçaların en alt ucu tabana bu kadar yakın olmalı
    clahe_kirpma: float = 2.5
    # Paslı nervürlü çelik, tabanının oturduğu açık gri betondan ve gökyüzünden koyudur. Güneş
    # parlamasıyla filizlerin açık göründüğü özel durumlarda False yapılabilir.
    filiz_koyu: bool = True


def _arama_maskesi(shape, poz: Poz, yukseklik: float, pay_px: int) -> np.ndarray:
    """Arama yapılacak bölge: kolon üstü + filiz hacmi; kolonun yan yüzleri çıkarılır."""
    W, D = poz.en, poz.boy
    noktalar = np.array([[x, y, z] for z in np.linspace(0, yukseklik, 6)
                         for x, y in ((0, 0), (W, 0), (W, D), (0, D))], float)
    try:
        px = poz.projekte(noktalar)
    except cv2.error:
        px = poz.projekte(noktalar[:4])
    maske = np.zeros(shape[:2], np.uint8)
    hull = cv2.convexHull(px.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(maske, hull, 255)
    if pay_px > 0:
        maske = cv2.dilate(maske, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pay_px + 1, 2 * pay_px + 1)))
    # Kolonun yan yüzleri (üst yüzeyin altı) çıkarılır: kolonun düşey köşe kenarları filiz
    # doğrultusundadır ve öndeki filizlerle birleşip tabanı aşağı kaydırır. Yukarıdan bakan
    # kamerada filizler hiçbir zaman yan yüzlerin önünde görünmez.
    yan = np.zeros(shape[:2], np.uint8)
    alt_noktalar = np.array([[x, y, z] for z in (0.0, -max(W, D) * 4)
                             for x, y in ((0, 0), (W, 0), (W, D), (0, D))], float)
    try:
        ypx = poz.projekte(alt_noktalar)
        cv2.fillConvexPoly(yan, cv2.convexHull(ypx.astype(np.float32)).astype(np.int32), 255)
        ust = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(ust, poz.projekte(alt_noktalar[:4]).astype(np.int32), 255)
        maske[(yan > 0) & (ust == 0)] = 0
    except cv2.error:
        pass
    return maske


def _mm_basina_px(poz: Poz) -> float:
    """Kolon merkezinde, filizlerin orta yüksekliğinde 1 mm'nin yaklaşık piksel karşılığı."""
    M = np.array([[poz.en / 2, poz.boy / 2, 600.0]])
    return float(poz.kalib.K[0, 0] / poz.kamera_derinligi(M)[0])


@dataclass
class CizgiSonucu:
    """Arama alanında bulunan düz çizgi parçaları (fotoğraf koordinatında, bozulmalı piksel)."""

    uc1: np.ndarray            # (N, 2) parçaların bir ucu
    uc2: np.ndarray            # (N, 2) parçaların diğer ucu
    olcek: float               # hız için görüntünün küçültüldüğü oran
    beklenen_genislik: float   # filizin fotoğraftaki beklenen genişliği (piksel)
    gri: np.ndarray            # gri tonlu tam görüntü (sonraki adımlar kullanır)


def cizgileri_bul(img: np.ndarray, poz: Poz, cap_mm: float, ayar: TespitAyarlari = TespitAyarlari()) -> CizgiSonucu:
    """Tespitin ilk yarısı: arama alanı, CLAHE + Canny kenarları ve Hough ile düz çizgi parçaları.

    Kolonun üstü ve filiz hacmi dışındaki bölgeler (arka plan, kolonun yan yüzleri) aranmaz.
    Dönen parçalar henüz elenmemiştir; filiz olmayan çizgiler sonraki adımda ayıklanacak.
    """
    mm_px = _mm_basina_px(poz)
    beklenen_genislik = cap_mm * mm_px
    # Filiz en az ~7 piksel genişlikte kalacak şekilde küçült (hız için).
    olcek = float(np.clip(9.0 / max(beklenen_genislik, 1e-6), 0.25, 1.0))
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bos = CizgiSonucu(np.zeros((0, 2)), np.zeros((0, 2)), olcek, beklenen_genislik, gri)

    maske_tam = _arama_maskesi(gri.shape, poz, ayar.arama_yuksekligi_mm, int(3 * beklenen_genislik))
    ys, xs = np.nonzero(maske_tam)
    if len(xs) == 0:
        return bos
    # Yalnızca arama alanını kapsayan dikdörtgen işlenir.
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    kirp = gri[y0:y1, x0:x1]
    maske = maske_tam[y0:y1, x0:x1]
    if olcek < 1.0:
        kirp = cv2.resize(kirp, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        maske = cv2.resize(maske, (kirp.shape[1], kirp.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Yerel kontrastı artır (gölgeli bölgelerde de kenar çıksın), gürültüyü hafifçe yumuşat.
    clahe = cv2.createCLAHE(clipLimit=ayar.clahe_kirpma, tileGridSize=(8, 8))
    iyi = clahe.apply(kirp)
    iyi = cv2.GaussianBlur(iyi, (0, 0), 1.0)
    # Canny eşikleri görüntünün parlaklığına göre ayarlanır (karanlık/aydınlık fotoğraf).
    medyan = float(np.median(iyi[maske > 0])) if np.any(maske) else float(np.median(iyi))
    kenar = cv2.Canny(iyi, max(10, 0.4 * medyan), max(30, 1.0 * medyan), L2gradient=True)
    kenar[maske == 0] = 0

    # Olasılıksal Hough: en kısa parça ~120 mm'nin piksel karşılığı; aradaki kısa kopukluklar birleşir.
    w_olcekli = beklenen_genislik * olcek
    en_kisa = max(15, int(ayar.en_kucuk_parca_mm * mm_px * olcek))
    parcalar = cv2.HoughLinesP(kenar, 1, np.pi / 720, threshold=max(15, en_kisa // 2),
                               minLineLength=en_kisa, maxLineGap=max(4, int(2.5 * w_olcekli)))
    if parcalar is None:
        return bos
    parcalar = parcalar.reshape(-1, 4).astype(np.float64)
    # Küçültülmüş ve kırpılmış koordinatları tam fotoğraf koordinatına geri çevir.
    uc1 = parcalar[:, :2] / olcek + [x0, y0]
    uc2 = parcalar[:, 2:] / olcek + [x0, y0]
    return CizgiSonucu(uc1, uc2, olcek, beklenen_genislik, gri)
