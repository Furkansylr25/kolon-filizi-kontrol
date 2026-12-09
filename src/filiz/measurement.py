"""Filiz boyu, kenar mesafeleri ve eğiklik ölçümü (measurement modülü, 3. ve 5. hafta).

Yöntem (ışın–düzlem kesişimi)
-----------------------------
* **Taban:** Filizin betondan çıktığı pikselin ışını, kolon üst düzlemiyle (Z = 0) kesiştirilir.
  Böylece tabanın kolon üstündeki konumu milimetre olarak bulunur; kenar mesafeleri buradan çıkar.
* **Tek fotoğraf:** Filiz, kamera merkezi ile taban ve uç ışınlarının oluşturduğu düzlemde
  yatar. Düzlem içindeki doğrultusu, düşey doğrultunun bu düzleme izdüşümü kabul edilir
  (fotoğrafa dik yöndeki eğiklik görülemez). Uç noktası bu doğrunun uç ışınıyla kesişimidir.
* **İki veya dört fotoğraf:** Her fotoğraf filizin içinde yattığı bir düzlem verir; iki düzlemin
  kesişimi filizin gerçek 3B doğrultusudur. Böylece eğiklik de ölçülür. Uç noktası her
  fotoğraftaki uç ışınına en yakın noktaların ortalamasıdır.

Filizler K1 köşesinden başlayarak K1 → K2 → K3 → K4 yönünde, kolon merkezi etrafındaki açıya
göre numaralandırılır. Sahada metreyle ölçüm yapan ekip de aynı numaralandırmayı kullanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from filiz.geometry import GeometriHatasi, Poz, en_yakin_noktalar

# İki düzlem arasındaki açı bundan küçükse doğrultu güvenilir bulunamaz → tek fotoğraf yöntemi.
_EN_KUCUK_DUZLEM_ACISI_DERECE = 8.0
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


def filiz_dogrultusu(normaller: list[np.ndarray], oncel: float = 1e-3) -> tuple[np.ndarray, bool]:
    """Filizin 3B doğrultusu: tüm görüntü düzlemlerine en dik birim vektör.

    ``Σ (nᵢ·d)²`` en küçüklenir; ölçülemeyen yönlerde düşey doğrultu önceli (``oncel``) devreye
    girer. Bu sayede tek fotoğrafta yöntem "düşeyin düzleme izdüşümü" varsayımına iner,
    karşılıklı köşelerden çekimde yalnızca ölçülebilen eğiklik bileşeni bulunur.
    Dönüş: (doğrultu, eğiklik iki yatay doğrultuda da ölçüldü mü).
    """
    A = sum(np.outer(n, n) for n in normaller)
    oz_deger_A = np.sort(np.linalg.eigvalsh(A))
    A = A + oncel * (np.eye(3) - np.outer(_YUKARI, _YUKARI))
    w, v = np.linalg.eigh(A)
    d = v[:, 0]
    if d[2] < 0:
        d = -d
    tam = len(normaller) >= 2 and oz_deger_A[1] > np.sin(np.radians(_EN_KUCUK_DUZLEM_ACISI_DERECE)) ** 2
    return d, bool(tam)


def grubu_olc(gorunumler: list[TekGorunum]) -> tuple[np.ndarray, np.ndarray, float | None, bool]:
    """Aynı filize ait (farklı fotoğraflardaki) görünümlerden taban, uç, eğiklik.

    Dönüş: (taban, uç, eğiklik oranı veya None, eğiklik tam ölçüldü mü).
    """
    B = np.mean([g.taban for g in gorunumler], axis=0)
    B[2] = 0.0
    if len(gorunumler) == 1:
        # Tek fotoğraf: filiz görüntü düzleminde yatar; düzlemin düşeyden sapması eğikliğin
        # ölçülebilen (alt sınır) bileşenidir. Düzlem içindeki bileşen görülemez.
        yon, _ = filiz_dogrultusu([gorunumler[0].duzlem_normali])
        return B, gorunumler[0].uc, float(np.hypot(yon[0], yon[1]) / yon[2]), False
    yon, tam = filiz_dogrultusu([g.duzlem_normali for g in gorunumler])
    uclar = [en_yakin_noktalar(B, yon, g.kamera, g.uc_yonu)[0] for g in gorunumler]
    T = np.mean(uclar, axis=0)
    egiklik = float(np.hypot(yon[0], yon[1]) / yon[2])
    return B, T, egiklik, tam


def filizleri_eslestir(gorunumler: list[list[TekGorunum]], esik_mm: float = 40.0) -> list[list[tuple[int, int]]]:
    """Farklı fotoğraflardaki gözlemleri taban konumuna (kolon koordinatı) göre eşleştirir.

    Açgözlü en yakın komşu eşleştirmesi: önce birbirine en yakın tabanlar birleştirilir; aynı
    fotoğraftan iki gözlem aynı gruba girmez.
    """
    gruplar: list[list[tuple[int, int]]] = []
    merkezler: list[np.ndarray] = []
    for f, liste in enumerate(gorunumler):
        if not liste:
            continue
        adaylar = []
        for j, g in enumerate(liste):
            for k, m in enumerate(merkezler):
                d = float(np.linalg.norm(g.taban[:2] - m[:2]))
                if d <= esik_mm:
                    adaylar.append((d, j, k))
        adaylar.sort()
        kullanilan_j, kullanilan_k = set(), set()
        for d, j, k in adaylar:
            if j in kullanilan_j or k in kullanilan_k:
                continue
            if any(ff == f for ff, _ in gruplar[k]):
                continue
            gruplar[k].append((f, j))
            n = len(gruplar[k])
            merkezler[k] = merkezler[k] + (liste[j].taban - merkezler[k]) / n
            kullanilan_j.add(j)
            kullanilan_k.add(k)
        for j, g in enumerate(liste):
            if j not in kullanilan_j:
                gruplar.append([(f, j)])
                merkezler.append(g.taban.copy())
    return gruplar


def numaralandir_sirasi(tabanlar: list[np.ndarray], en: float, boy: float) -> list[int]:
    """Filizleri K1'den başlayıp K1 → K2 → K3 → K4 yönünde merkez etrafındaki açıya göre sıralar."""
    M = np.array([en / 2, boy / 2])
    a0 = np.arctan2(0 - M[1], 0 - M[0])
    # Küçük pay: tam K1 doğrultusundaki köşe filizi 2π yerine 0'a düşsün (ilk numara olsun).
    acilar = [((np.arctan2(b[1] - M[1], b[0] - M[0]) - a0 + 0.05) % (2 * np.pi)) for b in tabanlar]
    return list(np.argsort(acilar, kind="stable"))


def gruplari_olc(
    pozlar: list[Poz], gozlemler: list[list[FilizGozlemi]], gruplar: list[list[tuple[int, int]]],
    en: float, boy: float,
) -> list[FilizOlcumu]:
    """Eşleştirilmiş gözlem gruplarından filiz ölçümleri (numaralandırılmamış, grup sırasıyla)."""
    sonuc = []
    for grup in gruplar:
        tg = [tek_gorunum(pozlar[f], gozlemler[f][j]) for f, j in grup]
        B, T, egiklik, tam = grubu_olc(tg)
        ka, kb = _kenarlar(B, en, boy)
        sonuc.append(FilizOlcumu(
            no=0, taban_mm=B, uc_mm=T, boy_mm=float(np.linalg.norm(T - B)),
            kenar_a_mm=ka, kenar_b_mm=kb, egiklik=egiklik, foto_sayisi=len(grup), gozlemler=list(grup),
            egiklik_tam=tam,
        ))
    return sonuc


@dataclass
class KolonOlcumu:
    """Bir kolonun numaralandırılmış filiz ölçümleri ve hangi gözlemlerin eşleştiği."""
    filizler: list[FilizOlcumu]
    gruplar: list[list[tuple[int, int]]]


def kolonu_olc(pozlar: list[Poz], gozlemler: list[list[FilizGozlemi]], esik_mm: float = 40.0) -> KolonOlcumu:
    """Bir kolonun tüm fotoğraflarındaki gözlemlerden numaralı filiz ölçümleri."""
    if not pozlar:
        raise GeometriHatasi("En az bir fotoğraf gerekli.")
    en, boy = pozlar[0].en, pozlar[0].boy
    tg = [[tek_gorunum(p, g) for g in gl] for p, gl in zip(pozlar, gozlemler)]
    gruplar = filizleri_eslestir(tg, esik_mm)
    olcumler = gruplari_olc(pozlar, gozlemler, gruplar, en, boy)
    sira = numaralandir_sirasi([o.taban_mm for o in olcumler], en, boy)
    sirali_olcum = [olcumler[i] for i in sira]
    sirali_grup = [gruplar[i] for i in sira]
    for no, o in enumerate(sirali_olcum, start=1):
        o.no = no
    return KolonOlcumu(sirali_olcum, sirali_grup)
