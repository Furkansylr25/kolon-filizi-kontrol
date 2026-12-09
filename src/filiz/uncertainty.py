"""Monte Carlo ölçüm belirsizliği (uncertainty modülü, 5. hafta; JCGM 101 [10]).

Girdilerdeki rastgele hatalar benzetilir ve tüm ölçüm zinciri (poz → ışın–düzlem → filiz)
her örnekte yeniden çalıştırılır:

* köşe işaretleme hatası (piksel; varsayılan olarak köşelerin yeniden izdüşüm hatasından),
* filiz taban/uç noktası hatası (piksel),
* kolon üst kenarının metre ölçüm hatası (mm),
* odak uzaklığının göreli hatası (kalibrasyonun kaynağına göre).

Her filiz için boy ve kenar mesafesinin standart sapması bulunur. Kararda kullanılan hata payı,
``k × σ`` ile parametre dosyasındaki hedef hata payının büyüğüdür (k = 2, ≈ %95 güven).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from filiz.calibration import Kalibrasyon
from filiz.geometry import GeometriHatasi, Poz, poz_kestir
from filiz.measurement import FilizGozlemi, gruplari_olc


@dataclass(frozen=True)
class BelirsizlikAyarlari:
    """Monte Carlo ayarları: örnek sayısı ve her girdinin tahmini hatası."""
    ornek_sayisi: int = 300
    kose_sapmasi_px: float | None = None   # None → max(0.7, yeniden izdüşüm hatası)
    nokta_sapmasi_px: float = 1.5
    kolon_olcu_sapmasi_mm: float = 2.0
    kapsam_katsayisi: float = 2.0
    tohum: int = 7


@dataclass
class FilizBelirsizligi:
    """Bir filizin ölçümlerinin standart sapmaları (Monte Carlo sonucu)."""
    boy_std_mm: float
    kenar_a_std_mm: float
    kenar_b_std_mm: float
    egiklik_std: float | None

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {"boy_std_mm": round(self.boy_std_mm, 2), "kenar_a_std_mm": round(self.kenar_a_std_mm, 2),
                "kenar_b_std_mm": round(self.kenar_b_std_mm, 2),
                "egiklik_std": None if self.egiklik_std is None else round(self.egiklik_std, 4)}


def _kalib_olcekle(k: Kalibrasyon, carpan: float) -> Kalibrasyon:
    """Odak uzaklığını verilen oranda değiştirilmiş kalibrasyon kopyası."""
    K = k.K.copy()
    K[0, 0] *= carpan
    K[1, 1] *= carpan
    return replace(k, K=K)


def monte_carlo(
    pozlar: list[Poz], gozlemler: list[list[FilizGozlemi]], gruplar: list[list[tuple[int, int]]],
    ayar: BelirsizlikAyarlari = BelirsizlikAyarlari(),
) -> list[FilizBelirsizligi]:
    """Her filiz grubu için boy, kenar ve eğiklik standart sapmaları."""
    rng = np.random.default_rng(ayar.tohum)
    en, boy = pozlar[0].en, pozlar[0].boy
    n_grup = len(gruplar)
    boylar = np.full((ayar.ornek_sayisi, n_grup), np.nan)
    ka = np.full_like(boylar, np.nan)
    kb = np.full_like(boylar, np.nan)
    eg = np.full_like(boylar, np.nan)

    for s in range(ayar.ornek_sayisi):
        en_s = en + rng.normal(0, ayar.kolon_olcu_sapmasi_mm)
        boy_s = boy + rng.normal(0, ayar.kolon_olcu_sapmasi_mm)
        # Aynı telefonla çekilen fotoğraflar aynı (bilinmeyen) odak hatasını paylaşır.
        odak_carpani = 1 + rng.normal(0, pozlar[0].kalib.odak_goreli_sapma)
        try:
            yeni_pozlar = []
            for p in pozlar:
                sap = ayar.kose_sapmasi_px if ayar.kose_sapmasi_px is not None else max(0.7, p.yeniden_izdusum_px)
                k = p.koseler_px + rng.normal(0, sap, size=(4, 2))
                yeni_pozlar.append(poz_kestir(k, en_s, boy_s, _kalib_olcekle(p.kalib, odak_carpani)))
            yeni_gozlem = [
                [FilizGozlemi(tuple(np.add(g.taban_px, rng.normal(0, ayar.nokta_sapmasi_px, 2))),
                              tuple(np.add(g.uc_px, rng.normal(0, ayar.nokta_sapmasi_px, 2))))
                 for g in gl]
                for gl in gozlemler
            ]
            olc = gruplari_olc(yeni_pozlar, yeni_gozlem, gruplar, en_s, boy_s)
        except GeometriHatasi:
            continue
        for i, o in enumerate(olc):
            boylar[s, i] = o.boy_mm
            ka[s, i] = o.kenar_a_mm
            kb[s, i] = o.kenar_b_mm
            if o.egiklik is not None:
                eg[s, i] = o.egiklik

    sonuc = []
    for i in range(n_grup):
        egs = eg[:, i]
        sonuc.append(FilizBelirsizligi(
            boy_std_mm=float(np.nanstd(boylar[:, i])) if np.any(np.isfinite(boylar[:, i])) else float("nan"),
            kenar_a_std_mm=float(np.nanstd(ka[:, i])) if np.any(np.isfinite(ka[:, i])) else float("nan"),
            kenar_b_std_mm=float(np.nanstd(kb[:, i])) if np.any(np.isfinite(kb[:, i])) else float("nan"),
            egiklik_std=float(np.nanstd(egs)) if np.sum(np.isfinite(egs)) > 10 else None,
        ))
    return sonuc


def hata_payi(std: float, hedef: float, k: float = 2.0) -> float:
    """Kararda kullanılan hata payı: max(k·σ, hedef hata payı)."""
    if not np.isfinite(std):
        return hedef
    return max(k * std, hedef)
