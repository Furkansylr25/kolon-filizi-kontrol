"""Görüntü kalitesi kontrolü (quality modülü, 4. hafta).

**Köşelerden önce** (``goruntu_kalitesi``): çözünürlük, kalibrasyonla uyum ve genel keskinlik.
Uygun olmayan fotoğraf "ne yapılmalı" mesajıyla reddedilir (rapor 8.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from filiz.calibration import Kalibrasyon
from filiz.config import CekimEsikleri


@dataclass
class KaliteKontrolu:
    """Tek bir kontrol satırı: ölçülen değer, uygun aralık, sonuç ve kullanıcıya mesaj."""
    ad: str
    olculen: str
    uygun_aralik: str
    uygun: bool
    mesaj: str = ""
    engelleyici: bool = True   # False ise yalnızca uyarıdır, ölçümü durdurmaz

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {"ad": self.ad, "olculen": self.olculen, "uygun_aralik": self.uygun_aralik,
                "uygun": self.uygun, "mesaj": self.mesaj, "engelleyici": self.engelleyici}


@dataclass
class KaliteSonucu:
    """Bir fotoğrafın bütün kontrolleri."""
    kontroller: list[KaliteKontrolu] = field(default_factory=list)

    @property
    def gecti(self) -> bool:
        """Engelleyici kontrollerin hepsi uygunsa True (uyarılar ölçümü durdurmaz)."""
        return all(k.uygun or not k.engelleyici for k in self.kontroller)

    @property
    def mesajlar(self) -> list[str]:
        """Uygun olmayan kontrollerin kullanıcıya gösterilecek mesajları."""
        return [k.mesaj for k in self.kontroller if not k.uygun and k.mesaj]

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {"gecti": self.gecti, "kontroller": [k.sozluk() for k in self.kontroller], "mesajlar": self.mesajlar}


def keskinlik(gri: np.ndarray, maske: np.ndarray | None = None) -> float:
    """Laplas varyansı [8]; görüntü uzun kenarı 1600 piksele ölçeklenerek hesaplanır.

    Ölçekleme, farklı çözünürlükteki fotoğrafların aynı eşikle karşılaştırılmasını sağlar.
    """
    olcek = 1600 / max(gri.shape)
    kucuk = cv2.resize(gri, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(kucuk, cv2.CV_64F, ksize=3)
    if maske is not None:
        m = cv2.resize(maske.astype(np.uint8), (kucuk.shape[1], kucuk.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if m.sum() > 100:
            return float(lap[m].var())
    return float(lap.var())


def goruntu_kalitesi(img: np.ndarray, kalib: Kalibrasyon | None, esik: CekimEsikleri,
                     exif_var: bool | None = None) -> KaliteSonucu:
    """Köşeler işaretlenmeden önce: çözünürlük, kalibrasyonla uyum, EXIF ve keskinlik kontrolü."""
    s = KaliteSonucu()
    h, w = img.shape[:2]
    kisa = min(h, w)
    s.kontroller.append(KaliteKontrolu(
        "Çözünürlük", f"{w}×{h}", f"kısa kenar ≥ {esik.en_kucuk_kisa_kenar_piksel} px",
        kisa >= esik.en_kucuk_kisa_kenar_piksel,
        "Yeniden yükleyin: fotoğraf küçültülmüş. WhatsApp gibi sıkıştıran uygulamalar yerine orijinal dosyayı aktarın.",
    ))
    if kalib is not None:
        uyumlu = (w, h) in ((kalib.genislik, kalib.yukseklik), (kalib.yukseklik, kalib.genislik))
        s.kontroller.append(KaliteKontrolu(
            "Kalibrasyonla aynı çözünürlük", f"{w}×{h}", f"{kalib.genislik}×{kalib.yukseklik}", uyumlu,
            "Yeniden çekin: fotoğraf kalibre edilen telefon/lensle veya aynı çözünürlükte çekilmemiş. "
            "Ana kamera 1x kullanın, fotoğrafı kırpmayın.",
        ))
        if kalib.kaynak == "yaklasik":
            s.kontroller.append(KaliteKontrolu(
                "Kalibrasyon türü", "yaklaşık", "dama tahtası", False,
                "Uyarı: telefon dama tahtasıyla kalibre edilmedi; ölçüm belirsizliği daha yüksektir.",
                engelleyici=False,
            ))
    if exif_var is False:
        s.kontroller.append(KaliteKontrolu(
            "Orijinal dosya (EXIF)", "yok", "var", False,
            "Uyarı: fotoğrafın kamera bilgisi silinmiş; dosya bir uygulama tarafından yeniden kaydedilmiş olabilir.",
            engelleyici=False,
        ))
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = keskinlik(gri)
    s.kontroller.append(KaliteKontrolu(
        "Keskinlik (tüm görüntü)", f"{k:.0f}", f"≥ {esik.en_kucuk_keskinlik:g}", k >= esik.en_kucuk_keskinlik,
        "Yeniden çekin: fotoğraf bulanık. Beton üst yüzeyine dokunarak netleyin ve telefonu sabit tutun.",
    ))
    return s
