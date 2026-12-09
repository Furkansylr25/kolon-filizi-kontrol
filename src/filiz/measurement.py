"""Filiz boyu ve kenar mesafeleri ölçümü (measurement modülü, 3. hafta).

Yöntem (ışın–düzlem kesişimi)
-----------------------------
* **Taban:** Filizin betondan çıktığı pikselin ışını, kolon üst düzlemiyle (Z = 0) kesiştirilir.
  Böylece tabanın kolon üstündeki konumu milimetre olarak bulunur; kenar mesafeleri buradan çıkar.
* **Tek fotoğraf:** Filiz, kamera merkezi ile taban ve uç ışınlarının oluşturduğu düzlemde
  yatar. Düzlem içindeki doğrultusu, düşey doğrultunun bu düzleme izdüşümü kabul edilir
  (fotoğrafa dik yöndeki eğiklik görülemez). Uç noktası bu doğrunun uç ışınıyla kesişimidir.
* Çok fotoğrafla ölçüm ve eğiklik 5. haftada eklenecek.

Filizler K1 köşesinden başlayarak K1 → K2 → K3 → K4 yönünde, kolon merkezi etrafındaki açıya
göre numaralandırılır. Sahada metreyle ölçüm yapan ekip de aynı numaralandırmayı kullanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from filiz.geometry import GeometriHatasi, Poz, en_yakin_noktalar

_YUKARI = np.array([0.0, 0.0, 1.0])


@dataclass
class FilizGozlemi:
    """Bir filizin bir fotoğraftaki görüntüsü: taban ve uç pikselleri."""

    taban_px: tuple[float, float]
    uc_px: tuple[float, float]
    kaynak: str = "kullanici"   # "otomatik" | "kullanici"
    guven: float = 1.0

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {"taban_px": [float(v) for v in self.taban_px], "uc_px": [float(v) for v in self.uc_px],
                "kaynak": self.kaynak, "guven": float(self.guven)}

    @classmethod
    def sozlukten(cls, v: dict) -> "FilizGozlemi":
        """Sözlükten (JSON'dan) gözlem oluşturur."""
        return cls(tuple(v["taban_px"]), tuple(v["uc_px"]), v.get("kaynak", "kullanici"), float(v.get("guven", 1.0)))


@dataclass
class TekGorunum:
    """Bir gözlemin tek fotoğraftan 3B karşılığı."""

    taban: np.ndarray      # (3,) mm, Z = 0
    uc: np.ndarray         # (3,) mm, tek fotoğraf varsayımıyla
    duzlem_normali: np.ndarray
    kamera: np.ndarray
    uc_yonu: np.ndarray


@dataclass
class FilizOlcumu:
    """Bir filizin ölçüm sonucu (mm): taban, uç, boy, kenar mesafeleri ve eğiklik."""
    no: int
    taban_mm: np.ndarray
    uc_mm: np.ndarray
    boy_mm: float
    kenar_a_mm: float          # en doğrultusunda en yakın kenara (K1–K4 veya K2–K3) uzaklık
    kenar_b_mm: float          # boy doğrultusunda en yakın kenara (K1–K2 veya K3–K4) uzaklık
    egiklik: float | None      # yatay sapma / düşey yükseklik (oran); egiklik_tam False ise alt sınır
    foto_sayisi: int
    gozlemler: list[tuple[int, int]] = field(default_factory=list)  # (foto sırası, gözlem sırası)
    # False: fotoğraflar eğikliğin yalnızca bir yatay bileşenini görebildi (ör. karşılıklı köşeler);
    # bu durumda ``egiklik`` gerçek eğikliğin alt sınırıdır.
    egiklik_tam: bool = False

    @property
    def en_yakin_kenar_mm(self) -> float:
        """Filiz ekseninin en yakın kolon kenarına uzaklığı."""
        return min(self.kenar_a_mm, self.kenar_b_mm)

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {
            "no": self.no,
            "taban_mm": [round(float(v), 2) for v in self.taban_mm],
            "uc_mm": [round(float(v), 2) for v in self.uc_mm],
            "boy_mm": round(self.boy_mm, 1),
            "kenar_a_mm": round(self.kenar_a_mm, 1),
            "kenar_b_mm": round(self.kenar_b_mm, 1),
            "egiklik": None if self.egiklik is None else round(self.egiklik, 4),
            "egiklik_tam": self.egiklik_tam,
            "foto_sayisi": self.foto_sayisi,
            "gozlemler": [list(g) for g in self.gozlemler],
        }


def tek_gorunum(poz: Poz, g: FilizGozlemi) -> TekGorunum:
    """Tek fotoğraftaki gözlemi 3B'ye taşır: taban ışın–düzlem kesişimi, uç düşey varsayımı."""
    B = poz.duzlem_kesisimi(np.array([g.taban_px]), 0.0)[0]
    C, d = poz.isinlar(np.array([g.uc_px]))
    d_uc = d[0]
    n = np.cross(B - C, d_uc)
    norm = np.linalg.norm(n)
    if norm < 1e-9:
        raise GeometriHatasi("Taban ve uç aynı ışın üzerinde; filiz tam kameraya doğru uzanıyor.")
    n /= norm
    yon = _YUKARI - (_YUKARI @ n) * n
    yon /= np.linalg.norm(yon)
    P1, _, _, _ = en_yakin_noktalar(B, yon, C, d_uc)
    return TekGorunum(taban=B, uc=P1, duzlem_normali=n, kamera=C, uc_yonu=d_uc)


def _kenarlar(B: np.ndarray, en: float, boy: float) -> tuple[float, float]:
    """Taban noktasının en ve boy doğrultusunda en yakın kenara uzaklıkları."""
    x, y = float(B[0]), float(B[1])
    return min(x, en - x), min(y, boy - y)


def numaralandir_sirasi(tabanlar: list[np.ndarray], en: float, boy: float) -> list[int]:
    """Filizleri K1'den başlayıp K1 → K2 → K3 → K4 yönünde merkez etrafındaki açıya göre sıralar."""
    M = np.array([en / 2, boy / 2])
    a0 = np.arctan2(0 - M[1], 0 - M[0])
    # Küçük pay: tam K1 doğrultusundaki köşe filizi 2π yerine 0'a düşsün (ilk numara olsun).
    acilar = [((np.arctan2(b[1] - M[1], b[0] - M[0]) - a0 + 0.05) % (2 * np.pi)) for b in tabanlar]
    return list(np.argsort(acilar, kind="stable"))


@dataclass
class KolonOlcumu:
    """Bir kolonun numaralandırılmış filiz ölçümleri ve hangi gözlemlerin eşleştiği."""
    filizler: list[FilizOlcumu]
    gruplar: list[list[tuple[int, int]]]


def kolonu_olc(pozlar: list[Poz], gozlemler: list[list[FilizGozlemi]]) -> KolonOlcumu:
    """Bir kolonun gözlemlerinden numaralı filiz ölçümleri (3. hafta: tek fotoğraf)."""
    if not pozlar:
        raise GeometriHatasi("En az bir fotoğraf gerekli.")
    if len(pozlar) > 1:
        raise GeometriHatasi("Çok fotoğrafla ölçüm henüz yok (5. hafta); tek fotoğraf verin.")
    poz = pozlar[0]
    olcumler, gruplar = [], []
    for j, g in enumerate(gozlemler[0]):
        t = tek_gorunum(poz, g)
        ka, kb = _kenarlar(t.taban, poz.en, poz.boy)
        olcumler.append(FilizOlcumu(
            no=0, taban_mm=t.taban, uc_mm=t.uc, boy_mm=float(np.linalg.norm(t.uc - t.taban)),
            kenar_a_mm=ka, kenar_b_mm=kb, egiklik=None, foto_sayisi=1, gozlemler=[(0, j)],
        ))
        gruplar.append([(0, j)])
    sira = numaralandir_sirasi([o.taban_mm for o in olcumler], poz.en, poz.boy)
    sirali_olcum = [olcumler[i] for i in sira]
    sirali_grup = [gruplar[i] for i in sira]
    for no, o in enumerate(sirali_olcum, start=1):
        o.no = no
    return KolonOlcumu(sirali_olcum, sirali_grup)
