"""Saha verisi formatı: metre ölçüm CSV'si ve ayarlama/test ayrımı.

Her filiz için bir satır girilir (rapor 9.1). Dosya Excel'de hazırlanabilir:
- ayraç ``;`` veya ``,`` olabilir (Türkçe Excel ``;`` kullanır),
- ondalık ayraç ``,`` veya ``.`` olabilir,
- kodlama UTF-8'dir (Excel'in "CSV UTF-8" seçeneği, BOM'lu da olur).
"""

from __future__ import annotations

import csv
import io
import random
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from filiz.config import DONATI_CAPLARI_MM

# Sütunlar bu adlarla ve bu sırayla yazılır.
SUTUNLAR: tuple[str, ...] = (
    "kolon",
    "kolon_en_mm",
    "kolon_boy_mm",
    "fotograflar",          # birden fazlaysa | ile ayrılır: S12_foto1|S12_foto2
    "filiz_no",
    "cap_mm",
    "boy_metre_mm",
    "boy_metre_tekrar_mm",  # ölçüm tekrarı yapılmadıysa boş
    "kenar_a_mm",
    "kenar_b_mm",
    "hava_isik",
    "not",
)
ZORUNLU_SUTUNLAR = frozenset(SUTUNLAR) - {"boy_metre_tekrar_mm", "hava_isik", "not"}


class VeriHatasi(Exception):
    """CSV dosyası okunamadığında veya içinde hatalı satır olduğunda fırlatılır."""


class MetreKaydi(BaseModel):
    """Bir filizin sahada metreyle alınan ölçümleri. Uzunluklar milimetredir."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kolon: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    kolon_en_mm: float = Field(ge=200, le=1000)
    kolon_boy_mm: float = Field(ge=200, le=1000)
    fotograflar: tuple[str, ...] = Field(min_length=1)
    filiz_no: int = Field(ge=1, le=40)
    cap_mm: int
    boy_metre_mm: float = Field(gt=0, le=5000)
    boy_metre_tekrar_mm: float | None = Field(default=None, gt=0, le=5000)
    kenar_a_mm: float = Field(ge=0, le=500)
    kenar_b_mm: float = Field(ge=0, le=500)
    hava_isik: str = ""
    not_: str = Field(default="", alias="not")

    @field_validator("cap_mm")
    @classmethod
    def _standart_cap(cls, v: int) -> int:
        """Filiz çapı TS 708'deki standart çaplardan biri olmalı."""
        if v not in DONATI_CAPLARI_MM:
            raise ValueError(f"{v} standart bir donatı çapı değil")
        return v

    @field_validator("fotograflar", mode="before")
    @classmethod
    def _fotograflari_bol(cls, v: object) -> object:
        """"S12_foto1|S12_foto2" metnini fotoğraf adları listesine böler."""
        if isinstance(v, str):
            return tuple(p.strip() for p in v.split("|") if p.strip())
        return v


def _sayi(metin: str) -> str | None:
    """'1.385,5' gibi değil, '1385,5' veya '1385.5' biçimini kabul eder; boşsa None."""
    metin = metin.strip()
    if not metin:
        return None
    return metin.replace(",", ".")


_SAYISAL = {
    "kolon_en_mm", "kolon_boy_mm", "filiz_no", "cap_mm",
    "boy_metre_mm", "boy_metre_tekrar_mm", "kenar_a_mm", "kenar_b_mm",
}


def _ayraci_bul(ilk_satir: str) -> str:
    """Başlık satırına bakarak ayracı seçer: noktalı virgül çoksa ";", değilse ","."""
    return ";" if ilk_satir.count(";") >= ilk_satir.count(",") else ","


def metre_csv_metninden_oku(metin: str, kaynak: str = "<metin>") -> list[MetreKaydi]:
    """CSV metnini okur ve tüm satırları doğrular. Hataların hepsi tek seferde raporlanır."""
    metin = metin.lstrip("﻿")
    satirlar = metin.splitlines()
    if not satirlar or not satirlar[0].strip():
        raise VeriHatasi(f"{kaynak}: dosya boş")

    okuyucu = csv.DictReader(io.StringIO(metin), delimiter=_ayraci_bul(satirlar[0]))
    basliklar = [b.strip() for b in (okuyucu.fieldnames or [])]
    eksik = ZORUNLU_SUTUNLAR - set(basliklar)
    fazla = set(basliklar) - set(SUTUNLAR)
    if eksik or fazla:
        parcalar = []
        if eksik:
            parcalar.append(f"eksik sütun: {', '.join(sorted(eksik))}")
        if fazla:
            parcalar.append(f"tanınmayan sütun: {', '.join(sorted(fazla))}")
        raise VeriHatasi(f"{kaynak}: başlık satırı hatalı ({'; '.join(parcalar)})")

    kayitlar: list[MetreKaydi] = []
    hatalar: list[str] = []
    for satir_no, ham in enumerate(okuyucu, start=2):
        if None in ham:  # başlıktan fazla hücre var (çoğunlukla ayraç karışıklığı)
            hatalar.append(f"  satır {satir_no}: başlıktaki sütun sayısından fazla hücre var")
            continue
        satir = {k.strip(): (v or "") for k, v in ham.items()}
        if not any(v.strip() for v in satir.values()):
            continue  # boş satır
        veri = {
            k: (_sayi(v) if k in _SAYISAL else v.strip())
            for k, v in satir.items()
        }
        veri = {k: v for k, v in veri.items() if v is not None}
        try:
            kayitlar.append(MetreKaydi.model_validate(veri))
        except ValidationError as e:
            for h in e.errors():
                alan = ".".join(str(p) for p in h["loc"]) or "satır"
                hatalar.append(f"  satır {satir_no}, {alan}: {h['msg']}")

    hatalar.extend(_tutarlilik_hatalari(kayitlar))
    if hatalar:
        raise VeriHatasi(f"{kaynak}: {len(hatalar)} hata bulundu:\n" + "\n".join(hatalar))
    if not kayitlar:
        raise VeriHatasi(f"{kaynak}: başlık var ama hiç ölçüm satırı yok")
    return kayitlar


def _tutarlilik_hatalari(kayitlar: list[MetreKaydi]) -> list[str]:
    """Aynı filizin iki kez yazılmasını ve bir kolonun farklı satırlarda farklı ölçüsünü yakalar."""
    hatalar: list[str] = []
    gorulen: set[tuple[str, int]] = set()
    kolon_olcusu: dict[str, tuple[float, float]] = {}
    for k in kayitlar:
        anahtar = (k.kolon, k.filiz_no)
        if anahtar in gorulen:
            hatalar.append(f"  {k.kolon} kolonunda filiz {k.filiz_no} birden fazla kez yazılmış")
        gorulen.add(anahtar)

        olcu = (k.kolon_en_mm, k.kolon_boy_mm)
        onceki = kolon_olcusu.setdefault(k.kolon, olcu)
        if onceki != olcu:
            hatalar.append(
                f"  {k.kolon} kolonunun ölçüsü satırlar arasında farklı: "
                f"{onceki[0]:g}×{onceki[1]:g} ve {olcu[0]:g}×{olcu[1]:g}"
            )
    return hatalar


def metre_csv_oku(yol: str | Path) -> list[MetreKaydi]:
    """Metre ölçüm CSV dosyasını okur (Excel'in BOM'lu UTF-8 çıktısı da kabul edilir)."""
    yol = Path(yol)
    try:
        metin = yol.read_text(encoding="utf-8-sig")
    except FileNotFoundError as e:
        raise VeriHatasi(f"CSV dosyası bulunamadı: {yol}") from e
    except UnicodeDecodeError as e:
        raise VeriHatasi(
            f"{yol}: UTF-8 değil. Excel'de 'Farklı Kaydet → CSV UTF-8' seçeneğini kullanın."
        ) from e
    return metre_csv_metninden_oku(metin, kaynak=str(yol))


def bos_sablon_yaz(yol: str | Path) -> None:
    """Yalnızca başlık satırı olan boş bir CSV şablonu yazar (Excel için BOM'lu, ';' ayraçlı)."""
    Path(yol).write_text(";".join(SUTUNLAR) + "\n", encoding="utf-8-sig")


@dataclass(frozen=True)
class VeriAyrimi:
    """Kolon kodlarının ayarlama ve test gruplarına ayrılmış hâli."""
    ayar: tuple[str, ...]
    test: tuple[str, ...]


def kolon_bazli_ayir(kolonlar: list[str] | set[str], ayar_orani: float = 0.3,
                     tohum: int = 2026) -> VeriAyrimi:
    """Kolonları ayarlama (≈%30) ve test (≈%70) gruplarına ayırır.

    Ayrım fotoğraf bazında değil kolon bazında yapılır; aynı kolonun fotoğrafları iki gruba
    dağılmaz. Sabit tohum sayesinde ayrım her çalıştırmada aynı çıkar.
    """
    if not 0 < ayar_orani < 1:
        raise ValueError("ayar_orani 0 ile 1 arasında olmalı")
    benzersiz = sorted(set(kolonlar))
    if len(benzersiz) < 2:
        raise ValueError("Ayrım için en az 2 farklı kolon gerekli")
    karisik = benzersiz[:]
    random.Random(tohum).shuffle(karisik)
    n_ayar = min(max(1, round(len(karisik) * ayar_orani)), len(karisik) - 1)
    return VeriAyrimi(ayar=tuple(sorted(karisik[:n_ayar])), test=tuple(sorted(karisik[n_ayar:])))
