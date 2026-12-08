"""Görüntü okuma/yazma yardımcıları.

OpenCV'nin ``imread`` fonksiyonu Windows'ta Türkçe karakterli yollarda (ör. ``Şantiye``)
çalışmadığı için dosyalar bayt olarak okunup ``imdecode`` ile çözülür. Telefon fotoğraflarındaki
EXIF yön bilgisi uygulanır; böylece kullanıcının ekranda gördüğü görüntüyle aynı yön kullanılır.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class GoruntuHatasi(Exception):
    """Görüntü okunamadığında fırlatılır."""


def _exif_yonu(veri: bytes) -> int:
    """Fotoğrafın EXIF yön etiketini okur (1 = düz); okunamazsa 1 döndürür."""
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(veri)) as im:
            return int(im.getexif().get(0x0112, 1))
    except Exception:  # noqa: BLE001
        return 1


def _yonu_uygula(img: np.ndarray, yon: int) -> np.ndarray:
    """EXIF yönüne göre görüntüyü döndürür; telefonda dik çekilen fotoğraf dik açılır."""
    if yon == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if yon == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if yon == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if yon == 2:
        return cv2.flip(img, 1)
    if yon == 4:
        return cv2.flip(img, 0)
    if yon == 5:
        return cv2.flip(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 1)
    if yon == 7:
        return cv2.flip(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    return img


def baytlardan_goruntu(veri: bytes, ad: str = "<yüklenen>") -> np.ndarray:
    """Yüklenen dosya baytlarını OpenCV görüntüsüne (BGR) çevirir; EXIF yönünü uygular."""
    img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise GoruntuHatasi(
            f"{ad}: görüntü çözülemedi. JPEG veya PNG yükleyin (iPhone'da HEIC yerine "
            "'En Uyumlu' biçimi seçin)."
        )
    return _yonu_uygula(img, _exif_yonu(veri))


def goruntu_oku(yol: str | Path) -> np.ndarray:
    """Dosyadan görüntü okur. Türkçe karakterli klasör adlarında da çalışır (cv2.imread çalışmaz)."""
    yol = Path(yol)
    try:
        veri = yol.read_bytes()
    except FileNotFoundError as e:
        raise GoruntuHatasi(f"Görüntü bulunamadı: {yol}") from e
    return baytlardan_goruntu(veri, str(yol))


def goruntu_yaz(yol: str | Path, img: np.ndarray, kalite: int = 92) -> None:
    """Görüntüyü dosyaya yazar (Türkçe karakterli yollar için imencode ile)."""
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    uzanti = yol.suffix.lower() or ".jpg"
    parametre = [cv2.IMWRITE_JPEG_QUALITY, kalite] if uzanti in (".jpg", ".jpeg") else []
    ok, kod = cv2.imencode(uzanti, img, parametre)
    if not ok:
        raise GoruntuHatasi(f"Görüntü yazılamadı: {yol}")
    yol.write_bytes(kod.tobytes())


def jpeg_baytlari(img: np.ndarray, kalite: int = 88) -> bytes:
    """Görüntüyü JPEG baytlarına çevirir (web arayüzüne göndermek için)."""
    ok, kod = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    if not ok:
        raise GoruntuHatasi("JPEG kodlanamadı")
    return kod.tobytes()
