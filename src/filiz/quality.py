"""Görüntü kalitesi ve çekim geometrisi kontrolü (quality modülü, 4. hafta).

İki aşaması vardır:

1. **Köşelerden önce** (``goruntu_kalitesi``): çözünürlük, kalibrasyonla uyum ve genel keskinlik.
2. **Köşelerden sonra** (``cekim_kontrolu``): kamera pozu hesaplandığı için yatay uzaklık, kamera
   yüksekliği, bakış açısı, filizin piksel genişliği ve köşe işaretleme hatası eşiklerle
   karşılaştırılır; sınır dışı çekim "ne yapılmalı" mesajıyla reddedilir (rapor 8.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from filiz.calibration import Kalibrasyon
from filiz.config import CekimEsikleri
from filiz.geometry import Poz, cekim_geometrisi, filiz_piksel_genisligi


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


def kolon_maskesi(shape: tuple[int, ...], poz: Poz, yukseklik_mm: float = 1500) -> np.ndarray:
    """Kolon üst yüzeyi ve üzerindeki filiz hacminin fotoğraftaki bölgesi."""
    W, D = poz.en, poz.boy
    noktalar = np.array([[x, y, z] for z in (0, yukseklik_mm) for x, y in ((0, 0), (W, 0), (W, D), (0, D))], float)
    px = poz.projekte(noktalar)
    maske = np.zeros(shape[:2], np.uint8)
    hull = cv2.convexHull(px.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(maske, hull, 1)
    return maske


def _aralik_metni(a, birim: str) -> str:
    """Aralığı ekranda gösterilecek metne çevirir (ör. "1.8–4.5 m")."""
    return f"{a.en_az:g}–{a.en_cok:g} {birim}"


def cekim_kontrolu(img: np.ndarray, poz: Poz, cap_mm: float, esik: CekimEsikleri,
                   kolon_boyutu_mm: float | None = None) -> KaliteSonucu:
    """Köşeler işaretlendikten sonra çekim geometrisi kontrolü ve yönlendirme mesajları."""
    s = KaliteSonucu()
    g = cekim_geometrisi(poz)

    yu = esik.yatay_uzaklik_m
    if g.yatay_uzaklik_m > yu.en_cok:
        m = f"Yeniden çekin: çok uzaktan çekilmiş. Yaklaşık {g.yatay_uzaklik_m - yu.en_cok + 0.25:.1f} m yaklaşıp aynı köşeden tekrar çekin."
    elif g.yatay_uzaklik_m < yu.en_az:
        m = f"Yeniden çekin: kolona çok yakınsınız. Yaklaşık {yu.en_az - g.yatay_uzaklik_m + 0.25:.1f} m geri gidin."
    else:
        m = ""
    s.kontroller.append(KaliteKontrolu("Yatay uzaklık", f"{g.yatay_uzaklik_m:.2f} m", _aralik_metni(yu, "m"),
                                       yu.icinde_mi(g.yatay_uzaklik_m), m))

    ky = esik.kamera_yuksekligi_m
    if g.kamera_yuksekligi_m < ky.en_az:
        m = "Yeniden çekin: telefon çok alçakta, kolonun üst yüzü yeterince görünmüyor. Telefonu göğüs hizasına kaldırın veya daha yüksek bir noktadan çekin."
    elif g.kamera_yuksekligi_m > ky.en_cok:
        m = "Yeniden çekin: telefon çok yüksekte. Göğüs hizasında tutun."
    else:
        m = ""
    s.kontroller.append(KaliteKontrolu("Kamera yüksekliği", f"{g.kamera_yuksekligi_m:.2f} m", _aralik_metni(ky, "m"),
                                       ky.icinde_mi(g.kamera_yuksekligi_m), m))

    ba = esik.bakis_acisi_derece
    if g.bakis_acisi_derece < ba.en_az:
        m = "Yeniden çekin: bakış açısı çok yatay; filiz tabanları görünmeyebilir. Daha yukarıdan, kolona doğru aşağı bakarak çekin."
    elif g.bakis_acisi_derece > ba.en_cok:
        m = "Yeniden çekin: kolona çok dik yukarıdan bakılıyor; filiz boyu kısalmış görünür. Biraz geri gidin."
    else:
        m = ""
    s.kontroller.append(KaliteKontrolu("Bakış açısı", f"{g.bakis_acisi_derece:.0f}°", _aralik_metni(ba, "°"),
                                       ba.icinde_mi(g.bakis_acisi_derece), m))

    fg = filiz_piksel_genisligi(poz, cap_mm)
    s.kontroller.append(KaliteKontrolu(
        "Filiz genişliği", f"{fg:.1f} piksel", f"≥ {esik.en_kucuk_filiz_genisligi_piksel:g} piksel",
        fg >= esik.en_kucuk_filiz_genisligi_piksel,
        f"Yeniden çekin: filiz fotoğrafta çok ince kaldı. Yaklaşık "
        f"{max(0.5, g.kolona_uzaklik_m * (1 - fg / esik.en_kucuk_filiz_genisligi_piksel)):.1f} m yaklaşıp aynı köşeden tekrar çekin.",
    ))

    s.kontroller.append(KaliteKontrolu(
        "Köşe işaretleme hatası", f"{poz.yeniden_izdusum_px:.1f} piksel", f"≤ {esik.en_buyuk_kose_hatasi_piksel:g} piksel",
        poz.yeniden_izdusum_px <= esik.en_buyuk_kose_hatasi_piksel,
        "Köşeleri yeniden işaretleyin: dört nokta, girilen kolon ölçüleriyle uyuşmuyor. "
        "Yakınlaştırıp tam beton köşesine dokunun ve en/boy değerlerini kontrol edin.",
    ))

    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = keskinlik(gri, kolon_maskesi(img.shape, poz))
    s.kontroller.append(KaliteKontrolu(
        "Keskinlik (kolon bölgesi)", f"{k:.0f}", f"≥ {esik.en_kucuk_keskinlik:g}", k >= esik.en_kucuk_keskinlik,
        "Yeniden çekin: kolon bölgesi bulanık. Beton üst yüzeyine dokunarak netleyin.",
    ))
    return s
