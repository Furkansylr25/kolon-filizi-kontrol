"""Ölçüm–metre karşılaştırması (evaluation modülü, 3. hafta ilk sürümü).

Sistemin ``sonuc.json`` çıktılarındaki filiz ölçümleri, sahada metreyle alınan ölçümlerle
(metre ölçüm CSV'si) **kolon kodu + filiz numarası** üzerinden eşleştirilir. Her filiz için
fark hesaplanır, ortalama mutlak hata (MAE) bulunur ve Markdown hata tablosu yazılır.

7. haftada bütün başarı ölçütleri ve grafiklerle genişletilecek.
"""

from __future__ import annotations

import json
from pathlib import Path

from filiz.data_format import metre_csv_oku


def sonuclari_oku(klasor: str | Path) -> list[dict]:
    """Klasör (ve alt klasörlerindeki) bütün ``sonuc.json`` dosyalarını okur."""
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(klasor).rglob("sonuc.json"))]


def olcum_metre_karsilastir(sonuclar: list[dict], csv_yolu: str | Path) -> list[dict]:
    """Ölçülen her filizi metre kaydıyla eşleştirir; farklar ölçülen − metre (mm)."""
    metre = {(k.kolon, k.filiz_no): k for k in metre_csv_oku(csv_yolu)}
    satirlar = []
    for s in sonuclar:
        for f in s["filizler"]:
            k = metre.get((s["kolon_kodu"], f["no"]))
            if k is None:
                continue  # metreyle ölçülmemiş filiz karşılaştırmaya girmez
            satirlar.append({
                "kolon": s["kolon_kodu"], "filiz_no": f["no"],
                "boy_olculen": f["boy_mm"], "boy_metre": k.boy_metre_mm,
                "boy_fark": f["boy_mm"] - k.boy_metre_mm,
                "kenar_a_fark": f["kenar_a_mm"] - k.kenar_a_mm,
                "kenar_b_fark": f["kenar_b_mm"] - k.kenar_b_mm,
            })
    return satirlar


def ortalama_mutlak_hata(farklar: list[float]) -> float | None:
    """Farkların mutlak değerlerinin ortalaması (MAE); liste boşsa None."""
    return sum(abs(v) for v in farklar) / len(farklar) if farklar else None


def hata_tablosu_yaz(satirlar: list[dict], yol: str | Path) -> Path:
    """Filiz bazında hata tablosunu ve boy/kenar MAE değerlerini Markdown olarak yazar."""
    yol = Path(yol)
    boy = ortalama_mutlak_hata([r["boy_fark"] for r in satirlar])
    kenar = ortalama_mutlak_hata([r[a] for r in satirlar for a in ("kenar_a_fark", "kenar_b_fark")])
    metin = ["# Ölçüm – metre karşılaştırması", "",
             "| Kolon | Filiz | Boy (sistem) | Boy (metre) | Boy farkı | Kenar a farkı | Kenar b farkı |",
             "|---|---|---|---|---|---|---|"]
    for r in satirlar:
        metin.append(f"| {r['kolon']} | {r['filiz_no']} | {r['boy_olculen']:.1f} | {r['boy_metre']:.1f} | "
                     f"{r['boy_fark']:+.1f} | {r['kenar_a_fark']:+.1f} | {r['kenar_b_fark']:+.1f} |")
    metin += ["", f"Eşleşen filiz: {len(satirlar)}",
              f"Boy MAE: {'—' if boy is None else f'{boy:.1f} mm'}",
              f"Kenar MAE: {'—' if kenar is None else f'{kenar:.1f} mm'}", ""]
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text("\n".join(metin), encoding="utf-8")
    return yol
