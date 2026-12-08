"""Komut satırı: ``python -m filiz <komut>``.

Komutlar:
  config-dogrula YOL          YAML parametre dosyasını doğrular
  csv-dogrula YOL             metre ölçüm CSV'sini doğrular
  csv-sablon YOL              boş metre ölçüm CSV şablonu yazar
"""

from __future__ import annotations

import argparse
import sys

from filiz import __version__
from filiz.config import ConfigHatasi, ayarlari_yukle
from filiz.data_format import VeriHatasi, bos_sablon_yaz, metre_csv_oku


def _config_dogrula(a) -> int:
    """config-dogrula: YAML parametre dosyasını okur, doğrular ve kolonun özetini yazar."""
    ayarlar = ayarlari_yukle(a.yol)
    k = ayarlar.kolon
    print(f"Geçerli: {a.yol}")
    print(f"  Kolon {k.kolon_kodu}: {k.en_mm:g}×{k.boy_mm:g} mm, {k.filiz_adedi}Ø{k.filiz_capi_mm}, "
          f"{k.beton_sinifi.value} / {k.celik_sinifi.value}, Hn = {k.hn_mm:g} mm")
    print(f"  Kurallar: {ayarlar.kurallar.yonetmelik_surumu}")
    if not ayarlar.cekim.kesinlesti:
        print("  Uyarı: çekim eşikleri gerçek telefonla deneme çekimiyle henüz kesinleşmedi.")
    return 0


def _csv_dogrula(a) -> int:
    """csv-dogrula: metre ölçüm CSV'sini okur, hatasızsa filiz/kolon sayısını yazar."""
    kayitlar = metre_csv_oku(a.yol)
    kolonlar = sorted({k.kolon for k in kayitlar})
    tekrarli = sum(1 for k in kayitlar if k.boy_metre_tekrar_mm is not None)
    print(f"Geçerli: {a.yol}")
    print(f"  {len(kayitlar)} filiz, {len(kolonlar)} kolon, {tekrarli} filizde ölçüm tekrarı")
    return 0


def _csv_sablon(a) -> int:
    """csv-sablon: sahada doldurulacak boş metre ölçüm CSV'sini (yalnızca başlık) yazar."""
    bos_sablon_yaz(a.yol)
    print(f"Şablon yazıldı: {a.yol}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Komut satırı girişi: argümanları ayrıştırır, ilgili komutu çalıştırır, hata olursa 1 döndürür."""
    # Windows konsolunda Türkçe karakterler bozulmasın.
    for akis in (sys.stdout, sys.stderr):
        if hasattr(akis, "reconfigure") and (akis.encoding or "").lower().replace("-", "") != "utf8":
            akis.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(prog="filiz", description="Kolon filizi kalite kontrol araçları")
    p.add_argument("--version", action="version", version=f"filiz {__version__}")
    alt = p.add_subparsers(dest="komut", required=True)
    for ad, yardim, is_ in (
        ("config-dogrula", "YAML parametre dosyasını doğrular", _config_dogrula),
        ("csv-dogrula", "metre ölçüm CSV'sini doğrular", _csv_dogrula),
        ("csv-sablon", "boş metre ölçüm CSV şablonu yazar", _csv_sablon),
    ):
        s = alt.add_parser(ad, help=yardim)
        s.add_argument("yol")
        s.set_defaults(is_=is_)

    args = p.parse_args(argv)
    try:
        return args.is_(args)
    except (ConfigHatasi, VeriHatasi, FileNotFoundError) as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
