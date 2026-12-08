"""Kamera kalibrasyonu (calibration modülü, 2. hafta).

İki yol vardır:

1. **Dama tahtası kalibrasyonu** (asıl yöntem, Zhang [1]): Telefonla farklı açılardan çekilmiş
   dama tahtası fotoğraflarından kamera matrisi ``K`` ve lens bozulma katsayıları bulunur.
2. **Yaklaşık kalibrasyon** (yedek yol): Dama tahtası fotoğrafı yoksa odak uzaklığı EXIF'teki
   35 mm eşdeğer odaktan, o da yoksa telefon ana kameralarının tipik değerinden (≈26 mm
   eşdeğer) tahmin edilir; bozulma sıfır kabul edilir. Bu yolla yapılan ölçümlerde belirsizlik
   modülü odak uzaklığına daha geniş bir hata verir ve rapor bunu açıkça yazar.

Kolon boyutu değişince kalibrasyon tekrarlanmaz; yalnızca telefon veya lens değişince yapılır.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from filiz.goruntu import goruntu_oku

# Telefon ana kameralarının (1x) tipik 35 mm eşdeğer odak uzaklığı.
TIPIK_ODAK_35MM = 26.0
# 35 mm film karesinin köşegeni (mm).
_FILM_KOSEGENI_MM = float(np.hypot(36.0, 24.0))


class KalibrasyonHatasi(Exception):
    """Kalibrasyon yapılamadığında veya dosya bozuk olduğunda fırlatılır."""


@dataclass
class Kalibrasyon:
    """Kamera iç parametreleri. ``K`` 3×3, ``bozulma`` OpenCV sırasıyla (k1, k2, p1, p2, k3)."""

    K: np.ndarray
    bozulma: np.ndarray
    genislik: int
    yukseklik: int
    kaynak: Literal["dama", "yaklasik", "sentetik"] = "dama"
    rms_piksel: float | None = None
    foto_sayisi: int = 0
    aciklama: str = ""
    # Belirsizlik modülü için odak uzaklığının göreli standart sapması.
    odak_goreli_sapma: float = field(default=0.005)

    @property
    def fx(self) -> float:
        """Yatay odak uzaklığı (piksel)."""
        return float(self.K[0, 0])

    def cozunurluk_uyar_mi(self, genislik: int, yukseklik: int) -> bool:
        """Fotoğraf, kalibrasyondaki çözünürlükle birebir aynı mı?"""
        return (genislik, yukseklik) == (self.genislik, self.yukseklik)

    def dondurulmus(self) -> "Kalibrasyon":
        """Aynı kameranın 90° döndürülmüş (dikey ↔ yatay) fotoğrafı için kalibrasyon.

        Telefon fotoğrafı EXIF yönüne göre döndürülerek açıldığında genişlik ve yükseklik yer
        değiştirir. Saat yönünde 90° dönüşte (x', y') = (H − 1 − y, x) olur.
        """
        K = self.K
        yeni = np.array([
            [K[1, 1], 0.0, self.yukseklik - 1 - K[1, 2]],
            [0.0, K[0, 0], K[0, 2]],
            [0.0, 0.0, 1.0],
        ])
        d = self.bozulma.ravel().copy()
        if d.size >= 4:  # teğetsel katsayılar eksen değişiminde yer ve işaret değiştirir
            p1, p2 = d[2], d[3]
            d[2], d[3] = p2, -p1
        return Kalibrasyon(
            K=yeni, bozulma=d, genislik=self.yukseklik, yukseklik=self.genislik,
            kaynak=self.kaynak, rms_piksel=self.rms_piksel, foto_sayisi=self.foto_sayisi,
            aciklama=self.aciklama + " (90° döndürülmüş)", odak_goreli_sapma=self.odak_goreli_sapma,
        )

    def cozunurluge_uyarla(self, genislik: int, yukseklik: int) -> "Kalibrasyon":
        """Fotoğraf boyutuna uyan kalibrasyonu döndürür; uymuyorsa ``KalibrasyonHatasi``.

        Yalnızca aynı boyut veya 90° döndürülmüş boyut kabul edilir. Telefonun fotoğrafı
        küçültmesi (WhatsApp, HEIC → JPEG dönüşümü) kalibrasyonu geçersiz kılar (rapor S13).
        """
        if self.cozunurluk_uyar_mi(genislik, yukseklik):
            return self
        if (yukseklik, genislik) == (self.genislik, self.yukseklik):
            return self.dondurulmus()
        raise KalibrasyonHatasi(
            f"Fotoğraf çözünürlüğü ({genislik}×{yukseklik}) kalibrasyondakinden "
            f"({self.genislik}×{self.yukseklik}) farklı. Fotoğraf küçültülmüş veya başka bir "
            "telefon/lensle çekilmiş olabilir; orijinal dosyayı yükleyin."
        )

    # --- kayıt -----------------------------------------------------------------------------
    def sozluk(self) -> dict:
        """JSON dosyasına yazılabilir sözlük hâli."""
        return {
            "K": self.K.tolist(),
            "bozulma": self.bozulma.ravel().tolist(),
            "genislik": self.genislik,
            "yukseklik": self.yukseklik,
            "kaynak": self.kaynak,
            "rms_piksel": self.rms_piksel,
            "foto_sayisi": self.foto_sayisi,
            "aciklama": self.aciklama,
            "odak_goreli_sapma": self.odak_goreli_sapma,
        }

    @classmethod
    def sozlukten(cls, v: dict) -> "Kalibrasyon":
        """Sözlükten (JSON'dan) kalibrasyon oluşturur; bozuk veride KalibrasyonHatasi verir."""
        try:
            K = np.asarray(v["K"], dtype=float)
            if K.shape != (3, 3):
                raise ValueError("K 3×3 olmalı")
            return cls(
                K=K,
                bozulma=np.asarray(v.get("bozulma", [0, 0, 0, 0, 0]), dtype=float),
                genislik=int(v["genislik"]),
                yukseklik=int(v["yukseklik"]),
                kaynak=v.get("kaynak", "dama"),
                rms_piksel=v.get("rms_piksel"),
                foto_sayisi=int(v.get("foto_sayisi", 0)),
                aciklama=v.get("aciklama", ""),
                odak_goreli_sapma=float(v.get("odak_goreli_sapma", 0.005)),
            )
        except (KeyError, ValueError, TypeError) as e:
            raise KalibrasyonHatasi(f"Kalibrasyon verisi bozuk: {e}") from e

    def kaydet(self, yol: str | Path) -> None:
        """Kalibrasyonu JSON dosyasına yazar (klasör yoksa oluşturur)."""
        Path(yol).parent.mkdir(parents=True, exist_ok=True)
        Path(yol).write_text(json.dumps(self.sozluk(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def yukle(cls, yol: str | Path) -> "Kalibrasyon":
        """JSON dosyasından kalibrasyonu okur."""
        try:
            return cls.sozlukten(json.loads(Path(yol).read_text(encoding="utf-8")))
        except FileNotFoundError as e:
            raise KalibrasyonHatasi(f"Kalibrasyon dosyası bulunamadı: {yol}") from e
        except json.JSONDecodeError as e:
            raise KalibrasyonHatasi(f"Kalibrasyon dosyası okunamadı: {e}") from e


def odak_35mm_den_K(genislik: int, yukseklik: int, odak_35mm: float) -> np.ndarray:
    """35 mm eşdeğer odak uzaklığından piksel cinsinden ``K`` matrisi (köşegen eşlemesiyle)."""
    kosegen_px = float(np.hypot(genislik, yukseklik))
    f = odak_35mm * kosegen_px / _FILM_KOSEGENI_MM
    return np.array([[f, 0, (genislik - 1) / 2], [0, f, (yukseklik - 1) / 2], [0, 0, 1]], dtype=float)


def exif_odak_35mm(yol: str | Path) -> float | None:
    """Fotoğrafın EXIF'inden 35 mm eşdeğer odak uzaklığını okur; yoksa ``None``.

    WhatsApp gibi uygulamalar EXIF'i sildiği için bu bilgi çoğu zaman bulunmaz.
    """
    try:
        from PIL import Image

        with Image.open(yol) as im:
            exif = im.getexif().get_ifd(0x8769)
        deger = exif.get(41989)  # FocalLengthIn35mmFilm
        if deger:
            return float(deger)
    except Exception:  # noqa: BLE001 - EXIF okunamaması hata değildir
        return None
    return None


def yaklasik_kalibrasyon(genislik: int, yukseklik: int, odak_35mm: float | None = None) -> Kalibrasyon:
    """Dama tahtası fotoğrafı olmadığında kullanılan yaklaşık kalibrasyon."""
    kaynak_aciklama = "EXIF 35 mm eşdeğer odak" if odak_35mm else "telefon ana kamerası tipik değeri"
    odak = odak_35mm or TIPIK_ODAK_35MM
    return Kalibrasyon(
        K=odak_35mm_den_K(genislik, yukseklik, odak),
        bozulma=np.zeros(5),
        genislik=genislik,
        yukseklik=yukseklik,
        kaynak="yaklasik",
        aciklama=f"Yaklaşık kalibrasyon: {odak:g} mm eşdeğer odak ({kaynak_aciklama}), bozulma 0 kabul edildi.",
        # EXIF değeri ±%2, tipik değer ±%8 civarında sapabilir.
        odak_goreli_sapma=0.02 if odak_35mm else 0.08,
    )


@dataclass
class DamaSonucu:
    """Kalibrasyonda tek bir dama tahtası fotoğrafının sonucu (köşeler bulundu mu?)."""
    yol: str
    bulundu: bool


def dama_koselerini_bul(gri: np.ndarray, desen: tuple[int, int]) -> np.ndarray | None:
    """Dama tahtasının iç köşelerini alt piksel hassasiyetinde bulur."""
    bayrak = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    # Büyük fotoğraflarda arama küçültülmüş görüntüde yapılıp köşeler sonra hassaslaştırılır.
    olcek = min(1.0, 1600 / max(gri.shape))
    kucuk = cv2.resize(gri, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA) if olcek < 1 else gri
    bulundu, koseler = cv2.findChessboardCorners(kucuk, desen, bayrak)
    if not bulundu:
        return None
    koseler = (koseler / olcek).astype(np.float32)
    pencere = max(5, int(round(6 / olcek)))
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    return cv2.cornerSubPix(gri, koseler, (pencere, pencere), (-1, -1), kriter)


def kalibre_et(
    fotograflar: list[str | Path] | list[np.ndarray],
    desen: tuple[int, int] = (9, 6),
    kare_mm: float = 25.0,
) -> tuple[Kalibrasyon, list[DamaSonucu]]:
    """Dama tahtası fotoğraflarından kamera kalibrasyonu yapar.

    ``desen`` iç köşe sayısıdır (sütun, satır); A4 kağıda basılmış 10×7 karelik desen için (9, 6).
    En az 5 fotoğrafta desen bulunmalıdır.
    """
    nesne = np.zeros((desen[0] * desen[1], 3), np.float32)
    nesne[:, :2] = np.mgrid[0:desen[0], 0:desen[1]].T.reshape(-1, 2) * kare_mm

    nesne_noktalari, goruntu_noktalari, raporlar = [], [], []
    boyut: tuple[int, int] | None = None
    for i, f in enumerate(fotograflar):
        ad = str(f) if not isinstance(f, np.ndarray) else f"görüntü {i + 1}"
        img = goruntu_oku(f) if not isinstance(f, np.ndarray) else f
        gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        b = (gri.shape[1], gri.shape[0])
        if boyut is None:
            boyut = b
        elif b != boyut:
            raise KalibrasyonHatasi(f"{ad}: çözünürlük diğerlerinden farklı ({b[0]}×{b[1]} ≠ {boyut[0]}×{boyut[1]})")
        k = dama_koselerini_bul(gri, desen)
        raporlar.append(DamaSonucu(ad, k is not None))
        if k is not None:
            nesne_noktalari.append(nesne)
            goruntu_noktalari.append(k)

    if len(goruntu_noktalari) < 5 or boyut is None:
        raise KalibrasyonHatasi(
            f"Dama tahtası yalnızca {len(goruntu_noktalari)} fotoğrafta bulundu; en az 5 gerekli. "
            "Deseni farklı açılardan, tamamı kadrajda ve net olacak şekilde yeniden çekin."
        )

    rms, K, dist, _, _ = cv2.calibrateCamera(nesne_noktalari, goruntu_noktalari, boyut, None, None)
    return (
        Kalibrasyon(
            K=K, bozulma=dist.ravel(), genislik=boyut[0], yukseklik=boyut[1], kaynak="dama",
            rms_piksel=float(rms), foto_sayisi=len(goruntu_noktalari),
            aciklama=f"Dama tahtası kalibrasyonu: {len(goruntu_noktalari)} fotoğraf, desen {desen[0]}×{desen[1]}, kare {kare_mm:g} mm.",
            odak_goreli_sapma=0.005,
        ),
        raporlar,
    )
