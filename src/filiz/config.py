"""Parametre şemaları ve YAML okuma (config modülü).

Üç bölüm vardır:
- ``kolon``: kullanıcının girdiği kolon ve statik proje bilgileri,
- ``kurallar``: yönetmelikten gelen sınırlar ve her birinin kaynağı,
- ``cekim``: çekim geometrisi eşikleri (2. haftadaki deneme çekimleriyle kesinleşir).

Bu modül yalnızca girdinin biçimini ve fiziksel olarak mümkün olup olmadığını denetler.
Bir kolonun yönetmeliğe *uygun* olup olmadığına ``rules`` modülü (5. hafta) karar verir;
bu yüzden örneğin C20 beton burada reddedilmez, sonra "uygun değil" olarak raporlanır.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# TS 708'de tanımlı nervürlü donatı çapları (mm)
DONATI_CAPLARI_MM: frozenset[int] = frozenset({8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 32})


class ConfigHatasi(Exception):
    """Parametre dosyası okunamadığında veya geçersiz olduğunda fırlatılır."""


class BetonSinifi(str, Enum):
    """TS 500'deki beton sınıfları. Uygunluk kararı burada değil, rules modülünde verilir."""
    C16 = "C16"
    C18 = "C18"
    C20 = "C20"
    C25 = "C25"
    C30 = "C30"
    C35 = "C35"
    C40 = "C40"
    C45 = "C45"
    C50 = "C50"


class CelikSinifi(str, Enum):
    """Donatı çeliği sınıfları."""
    S420 = "S420"
    B420C = "B420C"
    B500C = "B500C"


class _Sema(BaseModel):
    """Bütün şemaların ortak ayarı: bilinmeyen anahtar yasak, nesneler değiştirilemez."""
    # Yazım hatalı (bilinmeyen) anahtarlar sessizce yok sayılmasın, hata versin.
    model_config = ConfigDict(extra="forbid", frozen=True)


class KolonParametreleri(_Sema):
    """Bir kolonun ölçüm için gereken bilgileri. Uzunluklar milimetredir."""

    kolon_kodu: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    en_mm: float = Field(
        ge=200, le=1000,
        description="Kolonun üst kenarında metreyle ölçülen gerçek en (proje ölçüsü değil).",
    )
    boy_mm: float = Field(
        ge=200, le=1000,
        description="Kolonun üst kenarında metreyle ölçülen gerçek boy (proje ölçüsü değil).",
    )
    filiz_capi_mm: int
    filiz_adedi: int = Field(ge=4, le=40)
    etriye_capi_mm: int
    paspayi_mm: float = Field(ge=10, le=80)
    eleman_konumu: Literal["dis", "ic"]
    beton_sinifi: BetonSinifi
    celik_sinifi: CelikSinifi
    hn_mm: float = Field(ge=1500, le=8000, description="Serbest kolon yüksekliği (statik projeden).")
    doseme_mesafesi_mm: float = Field(
        default=0, ge=0, le=1500,
        description="Döküm üstünden döşeme üstüne mesafe (statik projeden).",
    )

    @model_validator(mode="after")
    def _tutarlilik(self) -> "KolonParametreleri":
        """Çapların standart olduğunu ve paspayı + etriye + filizin kolona sığdığını denetler."""
        if self.filiz_capi_mm not in DONATI_CAPLARI_MM:
            raise ValueError(
                f"filiz_capi_mm={self.filiz_capi_mm} standart bir donatı çapı değil "
                f"(geçerli: {sorted(DONATI_CAPLARI_MM)})"
            )
        if self.etriye_capi_mm not in DONATI_CAPLARI_MM or self.etriye_capi_mm > 16:
            raise ValueError(f"etriye_capi_mm={self.etriye_capi_mm} geçersiz (8–16 mm arası standart çap)")
        # Paspayı + etriye + filiz iki yandan kolona sığmalı.
        gereken = 2 * (self.paspayi_mm + self.etriye_capi_mm + self.filiz_capi_mm)
        if gereken >= min(self.en_mm, self.boy_mm):
            raise ValueError(
                f"Paspayı, etriye ve filiz kolona sığmıyor: 2×({self.paspayi_mm}+{self.etriye_capi_mm}"
                f"+{self.filiz_capi_mm}) = {gereken:g} mm ≥ kısa kenar {min(self.en_mm, self.boy_mm):g} mm"
            )
        return self


class Kural(_Sema):
    """Tek bir sayısal kural: değeri ve nereden geldiği (PDF raporda gösterilir)."""

    deger: float
    birim: str
    kaynak: str = Field(min_length=3)
    madde_dogrulandi: bool = Field(
        default=False,
        description="Madde numarası Resmî Gazete / TSE metniyle karşılaştırıldı mı?",
    )


class KuralParametreleri(_Sema):
    """Yönetmelik sınırları ve hedef hata payları. Proje daha sıkıysa proje değeri yazılır."""

    yonetmelik_surumu: str = Field(min_length=3)
    kenetlenme_katsayisi: Kural
    en_kucuk_bindirme: Kural
    paspayi_dis_eleman: Kural
    paspayi_ic_eleman: Kural
    en_dusuk_beton_sinifi: BetonSinifi
    izinli_celik_siniflari: list[CelikSinifi] = Field(min_length=1)
    egiklik_siniri: Kural
    hata_payi_boy: Kural
    hata_payi_kenar: Kural

    @model_validator(mode="after")
    def _aralik(self) -> "KuralParametreleri":
        """Eğiklik sınırının 0–1 arasında, diğer kural değerlerinin pozitif olduğunu denetler."""
        if not 0 < self.egiklik_siniri.deger <= 1:
            raise ValueError("egiklik_siniri.deger 0 ile 1 arasında bir oran olmalı (ör. 1/6 ≈ 0.1667)")
        for ad in ("kenetlenme_katsayisi", "en_kucuk_bindirme", "paspayi_dis_eleman",
                   "paspayi_ic_eleman", "hata_payi_boy", "hata_payi_kenar"):
            if getattr(self, ad).deger <= 0:
                raise ValueError(f"{ad}.deger pozitif olmalı")
        return self


class Aralik(_Sema):
    """Bir alt–üst sınır çifti (ör. yatay uzaklık 1,8–4,5 m)."""
    en_az: float
    en_cok: float

    @model_validator(mode="after")
    def _sira(self) -> "Aralik":
        """Alt sınır üst sınırdan büyük girilmişse hata verir."""
        if self.en_az > self.en_cok:
            raise ValueError(f"en_az ({self.en_az}) en_cok ({self.en_cok}) değerinden büyük olamaz")
        return self

    def icinde_mi(self, deger: float) -> bool:
        """Değer sınırların içinde mi (sınırlar dahil)?"""
        return self.en_az <= deger <= self.en_cok


class CekimEsikleri(_Sema):
    """Çekim geometrisi kontrolü eşikleri (quality modülü, 4. hafta)."""

    kesinlesti: bool = Field(
        default=False,
        description="Eşikler deneme çekimleriyle kesinleştirildi mi? (2. hafta)",
    )
    yatay_uzaklik_m: Aralik
    kamera_yuksekligi_m: Aralik
    bakis_acisi_derece: Aralik
    en_kucuk_filiz_genisligi_piksel: float = Field(gt=0)
    en_buyuk_kose_hatasi_piksel: float = Field(gt=0)
    en_kucuk_keskinlik: float = Field(
        default=40, gt=0,
        description="Kolon bölgesinde Laplas varyansı alt sınırı (görüntü 1600 piksele ölçeklenerek).",
    )
    en_kucuk_kisa_kenar_piksel: int = Field(
        default=1500, gt=0,
        description="Fotoğrafın kısa kenarı bundan küçükse (sıkıştırılmış/küçültülmüş) reddedilir.",
    )


class Ayarlar(_Sema):
    """Bir parametre dosyasının tamamı."""

    kolon: KolonParametreleri
    kurallar: KuralParametreleri
    cekim: CekimEsikleri


def _hata_mesaji(hata: ValidationError) -> str:
    """Pydantic hatalarını "alan: neden" satırlarına çevirir (kullanıcıya gösterilir)."""
    satirlar = []
    for h in hata.errors():
        yer = ".".join(str(p) for p in h["loc"]) or "(kök)"
        satirlar.append(f"  - {yer}: {h['msg']}")
    return "\n".join(satirlar)


def ayarlari_sozlukten_oku(veri: object) -> Ayarlar:
    """Python sözlüğünden ``Ayarlar`` üretir; hata varsa anlaşılır bir ``ConfigHatasi`` fırlatır."""
    if not isinstance(veri, dict):
        raise ConfigHatasi("Parametre dosyasının en üst düzeyi anahtar–değer listesi olmalı.")
    try:
        return Ayarlar.model_validate(veri)
    except ValidationError as e:
        raise ConfigHatasi("Parametre dosyası geçersiz:\n" + _hata_mesaji(e)) from e


def ayarlari_yukle(yol: str | Path) -> Ayarlar:
    """YAML parametre dosyasını okur ve doğrular."""
    yol = Path(yol)
    try:
        metin = yol.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ConfigHatasi(f"Parametre dosyası bulunamadı: {yol}") from e
    try:
        veri = yaml.safe_load(metin)
    except yaml.YAMLError as e:
        raise ConfigHatasi(f"YAML okunamadı ({yol}): {e}") from e
    return ayarlari_sozlukten_oku(veri)
