"""Uçtan uca ölçüm akışı (rapor 5.1), 3. hafta ilk sürümü: köşeler → poz → elle işaretlenen
filiz noktalarından ölçüm.

Hem komut satırı hem (ileride) web uygulaması bu modülü çağırır; böylece ölçüm mantığı
arayüzden bağımsız test edilebilir. Kalite kontrolü, otomatik tespit, belirsizlik ve kurallar
4. ve 5. haftalarda bu akışa eklenecek.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from filiz import __version__
from filiz.calibration import Kalibrasyon, KalibrasyonHatasi
from filiz.config import Ayarlar
from filiz.geometry import GeometriHatasi, Poz, cekim_geometrisi, poz_kestir
from filiz.measurement import FilizGozlemi, FilizOlcumu, kolonu_olc


@dataclass
class FotoGirdisi:
    """Ölçülecek bir fotoğraf: görüntü, işaretlenen köşeler ve elle işaretlenen filizler."""
    ad: str
    goruntu: np.ndarray
    koseler_px: np.ndarray | None = None
    filizler: list[FilizGozlemi] | None = None


@dataclass
class FotoSonucu:
    """Bir fotoğrafın işlenme sonucu: kamera pozu, çekim geometrisi ve kullanılan filizler."""
    ad: str
    genislik: int
    yukseklik: int
    olcume_katildi: bool = False
    koseler_px: list[list[float]] | None = None
    geometri: dict | None = None
    kullanilan_filizler: list[FilizGozlemi] = field(default_factory=list)
    hata: str | None = None
    poz: Poz | None = None

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli (poz nesnesi hariç)."""
        return {
            "ad": self.ad, "genislik": self.genislik, "yukseklik": self.yukseklik,
            "olcume_katildi": self.olcume_katildi, "koseler_px": self.koseler_px,
            "geometri": self.geometri,
            "kullanilan_filizler": [g.sozluk() for g in self.kullanilan_filizler],
            "hata": self.hata,
        }


@dataclass
class KolonSonucu:
    """Bir kolonun ölçüm sonucu: filiz ölçümleri ve uyarılar."""
    kolon_kodu: str
    tarih: str
    surum: str
    ayarlar: Ayarlar
    kalibrasyon: dict
    fotolar: list[FotoSonucu]
    filizler: list[FilizOlcumu]
    uyarilar: list[str] = field(default_factory=list)

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli (sonuc.json bunu kullanır)."""
        return {
            "kolon_kodu": self.kolon_kodu,
            "tarih": self.tarih,
            "surum": self.surum,
            "ayarlar": self.ayarlar.model_dump(mode="json"),
            "kalibrasyon": self.kalibrasyon,
            "fotolar": [f.sozluk() for f in self.fotolar],
            "filizler": [f.sozluk() for f in self.filizler],
            "uyarilar": self.uyarilar,
        }


class OlcumHatasi(Exception):
    """Ölçüm yapılamadığında (ör. hiçbir fotoğraf işlenemediğinde) fırlatılır."""


def fotografi_isle(foto: FotoGirdisi, ayarlar: Ayarlar, kalib: Kalibrasyon) -> FotoSonucu:
    """Tek fotoğraf: köşelerden kamera pozu, çekim geometrisi ve işaretlenen filizler."""
    h, w = foto.goruntu.shape[:2]
    sonuc = FotoSonucu(ad=foto.ad, genislik=w, yukseklik=h)
    if foto.koseler_px is None:
        sonuc.hata = "Köşeler işaretlenmedi."
        return sonuc
    try:
        k_uyumlu = kalib.cozunurluge_uyarla(w, h)
    except KalibrasyonHatasi as e:
        sonuc.hata = str(e)
        return sonuc

    koseler = np.asarray(foto.koseler_px, float).reshape(4, 2)
    try:
        poz = poz_kestir(koseler, ayarlar.kolon.en_mm, ayarlar.kolon.boy_mm, k_uyumlu)
    except GeometriHatasi as e:
        sonuc.hata = str(e)
        return sonuc
    sonuc.koseler_px = koseler.round(2).tolist()
    sonuc.poz = poz
    g = cekim_geometrisi(poz)
    sonuc.geometri = {k: round(v, 3) for k, v in g.__dict__.items()}
    sonuc.geometri["yeniden_izdusum_px"] = round(poz.yeniden_izdusum_px, 3)
    # 3. hafta: filizler elle işaretlenir; otomatik tespit 4. haftada eklenecek.
    sonuc.kullanilan_filizler = list(foto.filizler or [])
    return sonuc


def kolonu_degerlendir(ayarlar: Ayarlar, kalib: Kalibrasyon, fotolar: list[FotoGirdisi]) -> KolonSonucu:
    """Bir kolonun fotoğraflarını işler ve filiz bazında ölçümleri üretir."""
    islenmis = [fotografi_isle(f, ayarlar, kalib) for f in fotolar]
    uyarilar: list[str] = []
    kullanilan: list[FotoSonucu] = []
    for s in islenmis:
        if s.poz is None:
            uyarilar.append(f"{s.ad}: ölçüme katılmadı — {s.hata}")
            continue
        if not s.kullanilan_filizler:
            uyarilar.append(f"{s.ad}: fotoğrafta filiz işaretlenmedi.")
            continue
        kullanilan.append(s)
    if len(kullanilan) > 1:
        # Çok fotoğrafla eşleştirme 5. haftada; şimdilik ilk geçerli fotoğraf kullanılır.
        uyarilar.append("Birden fazla fotoğraf verildi; şimdilik yalnızca ilki ölçüldü.")
        kullanilan = kullanilan[:1]
    for s in islenmis:
        s.olcume_katildi = s in kullanilan

    kal_sozluk = {"kaynak": kalib.kaynak, "aciklama": kalib.aciklama, "rms_piksel": kalib.rms_piksel,
                  "genislik": kalib.genislik, "yukseklik": kalib.yukseklik}
    filizler: list[FilizOlcumu] = []
    if kullanilan:
        filizler = kolonu_olc([s.poz for s in kullanilan], [s.kullanilan_filizler for s in kullanilan]).filizler
    else:
        uyarilar.append("Ölçüm yapılamadı: geçerli fotoğraf yok.")

    return KolonSonucu(
        kolon_kodu=ayarlar.kolon.kolon_kodu, tarih=_dt.datetime.now().isoformat(timespec="seconds"),
        surum=__version__, ayarlar=ayarlar, kalibrasyon=kal_sozluk, fotolar=islenmis,
        filizler=filizler, uyarilar=uyarilar,
    )
