"""Yönetmelik ve proje kuralları; üç durumlu karar (rules modülü, 5. hafta).

Karar kuralı (rapor 5.2)
------------------------
Bir alt sınır için (ör. filiz boyu ≥ gerekli boy):

* ölçüm − hata payı ≥ sınır  → **uygun**
* ölçüm + hata payı < sınır  → **uygun değil**
* aksi halde (sınır hata aralığının içinde) → **şüpheli**, filiz metreyle ölçülür.

Üst sınırlar (eğiklik) için aynı kural ters yönde uygulanır. Her filiz ayrı değerlendirilir;
kolonun sonucu en kötü filizin sonucudur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from filiz.config import Ayarlar, BetonSinifi, CelikSinifi

# TS 500:2000 Tablo 3.1 — betonun karakteristik eksenel çekme dayanımı fctk (MPa).
FCTK_MPA: dict[BetonSinifi, float] = {
    BetonSinifi.C16: 1.4, BetonSinifi.C18: 1.5, BetonSinifi.C20: 1.6, BetonSinifi.C25: 1.8,
    BetonSinifi.C30: 1.9, BetonSinifi.C35: 2.1, BetonSinifi.C40: 2.2, BetonSinifi.C45: 2.3,
    BetonSinifi.C50: 2.5,
}
# Donatı çeliğinin karakteristik akma dayanımı fyk (MPa) — TS 708.
FYK_MPA: dict[CelikSinifi, float] = {CelikSinifi.S420: 420, CelikSinifi.B420C: 420, CelikSinifi.B500C: 500}
GAMMA_BETON = 1.5
GAMMA_CELIK = 1.15

_BETON_SIRASI = [b for b in BetonSinifi]


class Karar(str, Enum):
    """Bir filizin veya kolonun karar durumu."""
    UYGUN = "uygun"
    SUPHELI = "supheli"
    UYGUN_DEGIL = "uygun_degil"
    OLCULEMEDI = "olculemedi"

    @property
    def etiket(self) -> str:
        """Ekranda ve raporda gösterilen Türkçe ad."""
        return {"uygun": "Uygun", "supheli": "Şüpheli", "uygun_degil": "Uygun değil",
                "olculemedi": "Ölçülemedi"}[self.value]

    @property
    def buyuk_etiket(self) -> str:
        """Türkçe büyük harf (Python'un upper() fonksiyonu i → I yapar; doğrusu İ)."""
        return self.etiket.replace("i", "İ").replace("ı", "I").upper()

    @property
    def onem(self) -> int:
        """Kötülük sırası; kolonun kararı en önemli (en kötü) filiz kararıdır."""
        return {"uygun": 0, "olculemedi": 1, "supheli": 2, "uygun_degil": 3}[self.value]


def en_kotu(kararlar: list[Karar]) -> Karar:
    """Kararların en kötüsü; liste boşsa "ölçülemedi"."""
    return max(kararlar, key=lambda k: k.onem) if kararlar else Karar.OLCULEMEDI


def alt_sinir_karari(olcum: float, hata_payi: float, sinir: float) -> Karar:
    """Alt sınır kuralı (ör. boy ≥ gerekli boy) için hata paylı üç durumlu karar."""
    if olcum - hata_payi >= sinir:
        return Karar.UYGUN
    if olcum + hata_payi < sinir:
        return Karar.UYGUN_DEGIL
    return Karar.SUPHELI


def ust_sinir_karari(olcum: float, hata_payi: float, sinir: float) -> Karar:
    """Üst sınır kuralı (ör. eğiklik ≤ 1/6) için hata paylı üç durumlu karar."""
    if olcum + hata_payi <= sinir:
        return Karar.UYGUN
    if olcum - hata_payi > sinir:
        return Karar.UYGUN_DEGIL
    return Karar.SUPHELI


@dataclass(frozen=True)
class GerekliBoy:
    """Gerekli filiz boyu hesabı ve rapora yazılacak hesap adımları."""
    fyd_mpa: float
    fctd_mpa: float
    lb_mm: float
    l0_mm: float
    gerekli_boy_mm: float
    aciklama: list[str]


def gerekli_filiz_boyu(ayarlar: Ayarlar) -> GerekliBoy:
    """Kenetlenme, bindirme ve gerekli filiz boyu (rapor 5.2 örnek hesabı)."""
    k, kr = ayarlar.kolon, ayarlar.kurallar
    fyd = FYK_MPA[k.celik_sinifi] / GAMMA_CELIK
    fctd = round(FCTK_MPA[k.beton_sinifi] / GAMMA_BETON, 2)
    cap = k.filiz_capi_mm
    lb_formul = kr.kenetlenme_katsayisi.deger * (fyd / fctd) * cap
    lb = max(lb_formul, 20 * cap)  # TS 500: lb ≥ 20Ø
    l0 = max(lb, kr.en_kucuk_bindirme.deger)
    L = k.doseme_mesafesi_mm + k.hn_mm / 3 + l0
    aciklama = [
        f"fyd = {FYK_MPA[k.celik_sinifi]:g} / {GAMMA_CELIK} = {fyd:.0f} MPa; "
        f"fctd = {FCTK_MPA[k.beton_sinifi]:g} / {GAMMA_BETON} = {fctd:.2f} MPa",
        f"lb = {kr.kenetlenme_katsayisi.deger:g} × ({fyd:.0f} / {fctd:.2f}) × {cap} = {lb_formul:.0f} mm"
        + (f" → 20Ø alt sınırı nedeniyle {lb:.0f} mm" if lb > lb_formul else ""),
        f"l0 = max(lb, {kr.en_kucuk_bindirme.deger:g}) = {l0:.0f} mm",
        f"L = {k.doseme_mesafesi_mm:g} + {k.hn_mm:g} / 3 + {l0:.0f} = {L:.0f} mm",
    ]
    return GerekliBoy(fyd, fctd, lb, l0, L, aciklama)


def gerekli_paspayi(ayarlar: Ayarlar) -> float:
    """Gerekli paspayı: yönetmelik değeri ile projedeki değerin büyüğü."""
    k, kr = ayarlar.kolon, ayarlar.kurallar
    yonetmelik = kr.paspayi_dis_eleman.deger if k.eleman_konumu == "dis" else kr.paspayi_ic_eleman.deger
    return max(yonetmelik, k.paspayi_mm)  # proje daha sıkıysa proje değeri geçerli


@dataclass
class Kontrol:
    """Kolon düzeyinde bir kontrol (beton sınıfı, çelik sınıfı, filiz sayısı)."""
    ad: str
    olculen: str
    sinir: str
    karar: Karar
    kaynak: str = ""
    not_: str = ""

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {"ad": self.ad, "olculen": self.olculen, "sinir": self.sinir, "karar": self.karar.value,
                "kaynak": self.kaynak, "not": self.not_}


@dataclass
class FilizKarari:
    """Bir filizin boy, paspayı ve eğiklik kararları ile genel kararı."""
    no: int
    boy_mm: float
    boy_hata_payi_mm: float
    kenar_a_mm: float
    kenar_b_mm: float
    kenar_hata_payi_mm: float
    net_paspayi_mm: float
    egiklik: float | None
    boy_karari: Karar
    paspayi_karari: Karar
    egiklik_karari: Karar
    karar: Karar
    notlar: list[str] = field(default_factory=list)

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli."""
        return {
            "no": self.no, "boy_mm": round(self.boy_mm, 1), "boy_hata_payi_mm": round(self.boy_hata_payi_mm, 1),
            "kenar_a_mm": round(self.kenar_a_mm, 1), "kenar_b_mm": round(self.kenar_b_mm, 1),
            "kenar_hata_payi_mm": round(self.kenar_hata_payi_mm, 1),
            "net_paspayi_mm": round(self.net_paspayi_mm, 1),
            "egiklik": None if self.egiklik is None else round(self.egiklik, 4),
            "boy_karari": self.boy_karari.value, "paspayi_karari": self.paspayi_karari.value,
            "egiklik_karari": self.egiklik_karari.value, "karar": self.karar.value, "notlar": self.notlar,
        }


def filiz_karari(
    ayarlar: Ayarlar, no: int, boy_mm: float, kenar_a_mm: float, kenar_b_mm: float, egiklik: float | None,
    boy_hata_payi: float, kenar_hata_payi: float, egiklik_hata_payi: float = 0.03,
    egiklik_tam: bool = True,
) -> FilizKarari:
    """Bir filizin ölçümlerini kurallarla karşılaştırır; her kural ve filiz için karar verir."""
    k = ayarlar.kolon
    gb = gerekli_filiz_boyu(ayarlar)
    boy_k = alt_sinir_karari(boy_mm, boy_hata_payi, gb.gerekli_boy_mm)

    # Net paspayı: filiz eksenine olan kenar mesafesinden filiz yarıçapı ve etriye çapı çıkarılır.
    net = min(kenar_a_mm, kenar_b_mm) - k.filiz_capi_mm / 2 - k.etriye_capi_mm
    pas_k = alt_sinir_karari(net, kenar_hata_payi, gerekli_paspayi(ayarlar))

    notlar = []
    if egiklik is None:
        eg_k = Karar.OLCULEMEDI
        notlar.append("Eğiklik ölçülemedi (filiz yalnızca bir fotoğrafta görünüyor).")
    else:
        eg_k = ust_sinir_karari(egiklik, egiklik_hata_payi, ayarlar.kurallar.egiklik_siniri.deger)
        if not egiklik_tam and eg_k is not Karar.UYGUN_DEGIL:
            # Ölçülen değer gerçek eğikliğin alt sınırı; sınırı aşmıyorsa karar verilemez.
            eg_k = Karar.OLCULEMEDI
            notlar.append("Eğiklik yalnızca bir doğrultuda ölçülebildi (filiz tek fotoğrafta veya karşılıklı "
                          "köşelerden görünüyor); komşu köşeden de çekin ya da metreyle kontrol edin.")

    bilesen = [boy_k, pas_k] + ([eg_k] if eg_k is not Karar.OLCULEMEDI else [])
    karar = en_kotu(bilesen)
    # Eğikliği tam ölçülemeyen filiz "uygun" sayılmaz: eğik bir filiz tek görünümde düşey ve
    # boyu doğru görünebilir. Kusurlu filizi kaçırmamak en önemli ölçüttür (rapor 9.3).
    if eg_k is Karar.OLCULEMEDI and karar is Karar.UYGUN:
        karar = Karar.SUPHELI
    if boy_k is Karar.SUPHELI:
        notlar.append("Boy sınıra hata payından yakın: metreyle ölçün.")
    if pas_k is Karar.SUPHELI:
        notlar.append("Paspayı sınıra hata payından yakın: metreyle ölçün.")
    return FilizKarari(no, boy_mm, boy_hata_payi, kenar_a_mm, kenar_b_mm, kenar_hata_payi, net,
                       egiklik, boy_k, pas_k, eg_k, karar, notlar)


def kolon_kontrolleri(ayarlar: Ayarlar, olculen_filiz_sayisi: int) -> list[Kontrol]:
    """Filizden bağımsız kolon kontrolleri: beton/çelik sınıfı ve filiz sayısı."""
    k, kr = ayarlar.kolon, ayarlar.kurallar
    kontroller = []
    beton_ok = _BETON_SIRASI.index(k.beton_sinifi) >= _BETON_SIRASI.index(kr.en_dusuk_beton_sinifi)
    kontroller.append(Kontrol(
        "Beton sınıfı", k.beton_sinifi.value, f"en az {kr.en_dusuk_beton_sinifi.value}",
        Karar.UYGUN if beton_ok else Karar.UYGUN_DEGIL, "TBDY 2018, md. 7.2.5.1",
    ))
    celik_ok = k.celik_sinifi in kr.izinli_celik_siniflari
    kontroller.append(Kontrol(
        "Donatı sınıfı", k.celik_sinifi.value, ", ".join(c.value for c in kr.izinli_celik_siniflari),
        Karar.UYGUN if celik_ok else Karar.UYGUN_DEGIL, "TBDY 2018, md. 7.2.5.3 ve TS 708",
        "S420 koşullu kabul edilir" if k.celik_sinifi is CelikSinifi.S420 else "",
    ))
    kontroller.append(Kontrol(
        "Filiz sayısı", str(olculen_filiz_sayisi), f"projede {k.filiz_adedi}",
        Karar.UYGUN if olculen_filiz_sayisi == k.filiz_adedi else Karar.UYGUN_DEGIL, "Statik proje",
        "" if olculen_filiz_sayisi == k.filiz_adedi else "Eksik/fazla filiz: kullanıcı düzeltmesini ve sahayı kontrol edin.",
    ))
    return kontroller
