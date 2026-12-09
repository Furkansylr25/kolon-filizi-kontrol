"""Komut satırı: ``python -m filiz <komut>``.

Komutlar:
  config-dogrula YOL          YAML parametre dosyasını doğrular
  csv-dogrula YOL             metre ölçüm CSV'sini doğrular
  csv-sablon YOL              boş metre ölçüm CSV şablonu yazar
  olc IS.json                 elle işaretli noktalarla (JSON) bir kolonu ölçer, sonuc.json yazar
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from filiz import __version__
from filiz.calibration import KalibrasyonHatasi
from filiz.config import ConfigHatasi, ayarlari_yukle
from filiz.data_format import VeriHatasi, bos_sablon_yaz, metre_csv_oku
from filiz.geometry import GeometriHatasi
from filiz.goruntu import GoruntuHatasi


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


def _olc(a) -> int:
    """İş dosyası biçimi (3. hafta: elle işaretli noktaları JSON'dan okuma):

    {
      "ayarlar": "config/ornek_proje.yaml",
      "kalibrasyon": "data/kalibrasyon.json",
      "fotograflar": [
        {"dosya": "S12_foto1.jpg", "koseler_px": [[x,y],[x,y],[x,y],[x,y]],
         "filizler": [{"taban_px": [x,y], "uc_px": [x,y]}, ...]}
      ],
      "cikti": "ciktilar/S12"
    }
    """
    import numpy as np

    from filiz.boru_hatti import FotoGirdisi, kolonu_degerlendir
    from filiz.calibration import Kalibrasyon
    from filiz.goruntu import goruntu_oku
    from filiz.measurement import FilizGozlemi

    is_yolu = Path(a.is_dosyasi)
    taban = is_yolu.parent
    isd = json.loads(is_yolu.read_text(encoding="utf-8"))

    def yol(p):
        """İş dosyasındaki göreli yolları önce çalışma klasörüne, yoksa iş dosyasının klasörüne göre çözer."""
        p = Path(p)
        return p if p.is_absolute() or p.exists() else taban / p

    ayarlar = ayarlari_yukle(yol(isd["ayarlar"]))
    fotolar = []
    for f in isd["fotograflar"]:
        img = goruntu_oku(yol(f["dosya"]))
        # 3. hafta: filizlerin taban ve uç noktaları elle işaretlenir (otomatik tespit 4. haftada).
        filizler = [FilizGozlemi(tuple(x["taban_px"]), tuple(x["uc_px"])) for x in f["filizler"]]
        fotolar.append(FotoGirdisi(Path(f["dosya"]).stem, img, np.array(f["koseler_px"], float), filizler))
    kalib = Kalibrasyon.yukle(yol(isd["kalibrasyon"]))
    sonuc = kolonu_degerlendir(ayarlar, kalib, fotolar)
    cikti = Path(a.cikti or isd.get("cikti") or f"ciktilar/{ayarlar.kolon.kolon_kodu}")
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "sonuc.json").write_text(json.dumps(sonuc.sozluk(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Kolon {ayarlar.kolon.kolon_kodu}: {len(sonuc.filizler)} filiz ölçüldü")
    for u in sonuc.uyarilar:
        print("  ! " + u)
    for f in sonuc.filizler:
        print(f"  Filiz {f.no:2d}: boy {f.boy_mm:7.0f} mm, kenar {f.kenar_a_mm:4.0f}/{f.kenar_b_mm:4.0f} mm")
    print(f"Yazıldı: {cikti / 'sonuc.json'}")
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

    s = alt.add_parser("olc", help="JSON iş dosyasıyla bir kolonu ölçer")
    s.add_argument("is_dosyasi")
    s.add_argument("--cikti")
    s.set_defaults(is_=_olc)

    args = p.parse_args(argv)
    try:
        return args.is_(args)
    except (ConfigHatasi, VeriHatasi, KalibrasyonHatasi, GeometriHatasi, GoruntuHatasi, FileNotFoundError) as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
