"""Kamera pozu, ışın–düzlem kesişimi ve piksel–milimetre dönüşümü (geometry modülü, 2. hafta).

Kolon koordinat sistemi
-----------------------
Kullanıcı kolonun dört üst köşesini K1, K2, K3, K4 sırasıyla (çevre boyunca, herhangi bir
yönde) işaretler. Sistem şu koordinatları kullanır (milimetre):

* Başlangıç noktası K1, X ekseni K1 → K2 (kolonun **en** kenarı, ``en_mm``),
* Y ekseni K1 → K4 (kolonun **boy** kenarı, ``boy_mm``),
* Z ekseni betondan yukarı doğru (filizlerin uzandığı yön).

Kullanıcının köşeleri saat yönünde mi, tersinde mi işaretlediği sonucu değiştirmez: X–Y
sistemi işaretleme sırasından gelir, Z'nin işareti kameranın betonun üstünde olması koşuluyla
belirlenir (``Poz.yukari``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from filiz.calibration import Kalibrasyon


class GeometriHatasi(Exception):
    """Köşelerden kamera pozu hesaplanamadığında fırlatılır."""


def _nesne_noktalari(en: float, boy: float) -> np.ndarray:
    """Kolon üst yüzeyinin dört köşesi (mm): K1 = (0,0), K2 = (en,0), K3 = (en,boy), K4 = (0,boy)."""
    return np.array([[0, 0, 0], [en, 0, 0], [en, boy, 0], [0, boy, 0]], dtype=np.float64)


@dataclass
class Poz:
    """Bir fotoğrafın kolona göre kamera pozu."""

    kalib: Kalibrasyon
    rvec: np.ndarray
    tvec: np.ndarray
    en: float
    boy: float
    yukari: int                 # +1 veya −1: iç sistemde Z'nin yukarı mı aşağı mı baktığı
    koseler_px: np.ndarray      # 4×2, kullanılan (hassaslaştırılmış) köşe pikselleri
    yeniden_izdusum_px: float   # köşelerin yeniden izdüşüm hatası (RMS, piksel)

    @property
    def R(self) -> np.ndarray:
        """Dönme matrisi (rvec'ten)."""
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def _S(self) -> np.ndarray:
        """Köşe sırası ters verildiyse Z eksenini çeviren matris (kamera her zaman yukarıda kalsın)."""
        return np.diag([1.0, 1.0, float(self.yukari)])

    @property
    def kamera_merkezi(self) -> np.ndarray:
        """Kameranın kolon koordinatlarındaki konumu (mm, Z yukarı)."""
        C = -self.R.T @ self.tvec.reshape(3)
        return self._S @ C

    def projekte(self, P: np.ndarray) -> np.ndarray:
        """Kolon koordinatlarındaki (Z yukarı) noktaları piksele izdüşürür (lens bozulmasıyla)."""
        P = np.atleast_2d(np.asarray(P, dtype=np.float64)) @ self._S
        px, _ = cv2.projectPoints(P.reshape(-1, 1, 3), self.rvec, self.tvec, self.kalib.K, self.kalib.bozulma)
        return px.reshape(-1, 2)

    def kamera_derinligi(self, P: np.ndarray) -> np.ndarray:
        """Kolon koordinatındaki noktaların kameraya göre derinliği (mm)."""
        P = np.atleast_2d(np.asarray(P, dtype=np.float64)) @ self._S
        return (P @ self.R.T + self.tvec.reshape(1, 3))[:, 2]

    def isinlar(self, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Piksellerden geçen ışınlar: (kamera merkezi, birim yön vektörleri N×3), kolon sisteminde."""
        px = np.atleast_2d(np.asarray(px, dtype=np.float64))
        n = cv2.undistortPoints(px.reshape(-1, 1, 2), self.kalib.K, self.kalib.bozulma).reshape(-1, 2)
        d_kam = np.column_stack([n, np.ones(len(n))])
        d = d_kam @ self.R          # = (R^T d_kam^T)^T
        d = d @ self._S
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.kamera_merkezi, d

    def duzlem_kesisimi(self, px: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Piksellerin ışınlarının Z = z yatay düzlemiyle kesişimi (N×3, mm)."""
        C, d = self.isinlar(px)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - C[2]) / d[:, 2]
        if np.any(~np.isfinite(t)) or np.any(t <= 0):
            raise GeometriHatasi("Işın kolon üst düzlemini kameranın önünde kesmiyor (nokta ufkun üstünde).")
        return C[None, :] + t[:, None] * d


def kose_hassaslastir(gri: np.ndarray, koseler: np.ndarray, en_cok_kayma_px: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Elle işaretlenmiş köşeleri beton kenarına göre alt piksel düzeyinde hassaslaştırır.

    Köşe etrafında filiz veya gölge varsa ``cornerSubPix`` yanlış yere kayabilir; bu yüzden
    kayma ``en_cok_kayma_px`` değerini aşarsa kullanıcının noktası korunur.
    Dönüş: (yeni köşeler 4×2, her köşenin kayma miktarı).
    """
    koseler = np.asarray(koseler, dtype=np.float32).reshape(-1, 1, 2)
    olcek = max(gri.shape) / 4000.0
    pencere = max(3, int(round(5 * max(olcek, 0.4))))
    if en_cok_kayma_px is None:
        en_cok_kayma_px = 4.0 * max(olcek, 0.5)
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    yeni = cv2.cornerSubPix(gri, koseler.copy(), (pencere, pencere), (-1, -1), kriter)
    kayma = np.linalg.norm((yeni - koseler).reshape(-1, 2), axis=1)
    sonuc = np.where((kayma <= en_cok_kayma_px)[:, None], yeni.reshape(-1, 2), koseler.reshape(-1, 2))
    return sonuc.astype(np.float64), kayma


def poz_kestir(koseler_px: np.ndarray, en_mm: float, boy_mm: float, kalib: Kalibrasyon) -> Poz:
    """Dört üst köşeden kameranın kolona göre konumunu bulur (solvePnP, IPPE düzlemsel çözüm)."""
    kp = np.asarray(koseler_px, dtype=np.float64).reshape(4, 2)
    if len({(round(x, 1), round(y, 1)) for x, y in kp}) < 4:
        raise GeometriHatasi("Dört köşe birbirinden farklı noktalar olmalı.")
    # Dört nokta dışbükey bir dörtgen oluşturmalı (çapraz işaretleme hatasını yakala).
    alan_isaretleri = []
    for i in range(4):
        a, b, c = kp[i], kp[(i + 1) % 4], kp[(i + 2) % 4]
        alan_isaretleri.append(np.sign((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    if len(set(alan_isaretleri)) != 1:
        raise GeometriHatasi(
            "Köşeler kolonun çevresi boyunca sırayla işaretlenmeli (K1 → K2 → K3 → K4); "
            "işaretlenen dörtgen kendini kesiyor."
        )

    nesne = _nesne_noktalari(en_mm, boy_mm)
    ok, rvec, tvec = cv2.solvePnP(nesne, kp.reshape(-1, 1, 2), kalib.K, kalib.bozulma, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise GeometriHatasi("Kamera pozu hesaplanamadı.")
    rvec, tvec = cv2.solvePnPRefineLM(nesne, kp.reshape(-1, 1, 2), kalib.K, kalib.bozulma, rvec, tvec)

    R = cv2.Rodrigues(rvec)[0]
    C = -R.T @ tvec.reshape(3)
    yukari = 1 if C[2] >= 0 else -1

    tekrar, _ = cv2.projectPoints(nesne.reshape(-1, 1, 3), rvec, tvec, kalib.K, kalib.bozulma)
    hata = float(np.sqrt(np.mean(np.sum((tekrar.reshape(-1, 2) - kp) ** 2, axis=1))))

    poz = Poz(kalib=kalib, rvec=rvec.reshape(3), tvec=tvec.reshape(3), en=en_mm, boy=boy_mm,
              yukari=yukari, koseler_px=kp, yeniden_izdusum_px=hata)
    if np.any(poz.kamera_derinligi(nesne) <= 0):
        raise GeometriHatasi("Köşelerin bir kısmı kameranın arkasında kalıyor; işaretlemeyi kontrol edin.")
    return poz


@dataclass(frozen=True)
class CekimGeometrisi:
    """Fotoğrafın çekildiği konum: uzaklık, yükseklik ve bakış açısı (çekim kontrolünde kullanılır)."""
    yatay_uzaklik_m: float     # kamera ile kolon merkezi arasındaki yatay uzaklık
    kamera_yuksekligi_m: float  # kameranın beton üst yüzeyinden yüksekliği
    bakis_acisi_derece: float  # kolon merkezine bakış doğrultusunun yatayla açısı (aşağı +)
    kolona_uzaklik_m: float    # kamera ile kolon merkezi arasındaki düz uzaklık


def cekim_geometrisi(poz: Poz) -> CekimGeometrisi:
    """Kamera pozundan çekim geometrisini (uzaklık, yükseklik, bakış açısı) hesaplar."""
    C = poz.kamera_merkezi
    M = np.array([poz.en / 2, poz.boy / 2, 0.0])
    yatay = float(np.hypot(C[0] - M[0], C[1] - M[1]))
    return CekimGeometrisi(
        yatay_uzaklik_m=yatay / 1000,
        kamera_yuksekligi_m=float(C[2]) / 1000,
        bakis_acisi_derece=float(np.degrees(np.arctan2(C[2], yatay))),
        kolona_uzaklik_m=float(np.linalg.norm(C - M)) / 1000,
    )


def filiz_piksel_genisligi(poz: Poz, cap_mm: float) -> float:
    """Kolon merkezindeki bir filizin fotoğraftaki yaklaşık genişliği (piksel)."""
    M = np.array([[poz.en / 2, poz.boy / 2, 300.0]])
    derinlik = float(poz.kamera_derinligi(M)[0])
    return float(poz.kalib.K[0, 0]) * cap_mm / derinlik


def en_yakin_noktalar(C1: np.ndarray, d1: np.ndarray, C2: np.ndarray, d2: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """İki doğrunun birbirine en yakın noktaları: (P1, P2, t1, t2), P = C + t·d."""
    w = C1 - C2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    payda = a * c - b * b
    if abs(payda) < 1e-12:
        t1, t2 = 0.0, e / c
    else:
        t1 = (b * e - c * d) / payda
        t2 = (a * e - b * d) / payda
    return C1 + t1 * d1, C2 + t2 * d2, float(t1), float(t2)


def ust_yuzey_gorunumu(img: np.ndarray, poz: Poz, mm_basina_px: float = 1.0, kenar_mm: float = 60) -> np.ndarray:
    """Kolon üst yüzeyinin perspektifi düzeltilmiş (yukarıdan) görünümü — rapordaki görsel için."""
    W, D = poz.en, poz.boy
    x0, y0 = -kenar_mm, -kenar_mm
    gen = int((W + 2 * kenar_mm) * mm_basina_px)
    yuk = int((D + 2 * kenar_mm) * mm_basina_px)
    hedef = np.array([[0, 0], [gen - 1, 0], [gen - 1, yuk - 1], [0, yuk - 1]], dtype=np.float32)
    dunya = np.array([[x0, y0, 0], [W - x0, y0, 0], [W - x0, D - y0, 0], [x0, D - y0, 0]], dtype=np.float64)
    kaynak = poz.projekte(dunya).astype(np.float32)
    H = cv2.getPerspectiveTransform(kaynak, hedef)
    return cv2.warpPerspective(img, H, (gen, yuk), flags=cv2.INTER_LINEAR)
