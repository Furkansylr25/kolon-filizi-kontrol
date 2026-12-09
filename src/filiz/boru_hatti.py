"""Uçtan uca ölçüm akışı (rapor 5.1): kalite → köşeler → poz → çekim kontrolü → tespit →
ölçüm → belirsizlik → kurallar.

Hem komut satırı hem web uygulaması hem de değerlendirme betikleri bu modülü çağırır; böylece
ölçüm mantığı arayüzden bağımsız test edilebilir.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import cv2
import numpy as np

from filiz import __version__
from filiz.calibration import Kalibrasyon, KalibrasyonHatasi
from filiz.config import Ayarlar
from filiz.detection import TespitAyarlari, filizleri_bul
from filiz.geometry import GeometriHatasi, Poz, cekim_geometrisi, kose_hassaslastir, poz_kestir
from filiz.measurement import FilizGozlemi, FilizOlcumu, kolonu_olc
from filiz.quality import KaliteSonucu, cekim_kontrolu, goruntu_kalitesi
from filiz.rules import (FilizKarari, Karar, Kontrol, en_kotu, filiz_karari, gerekli_filiz_boyu,
                         kolon_kontrolleri)
from filiz.uncertainty import BelirsizlikAyarlari, FilizBelirsizligi, hata_payi, monte_carlo


@dataclass
class FotoGirdisi:
    """Ölçülecek bir fotoğraf: görüntü, işaretlenen köşeler ve (varsa) elle işaretlenen filizler."""
    ad: str
    goruntu: np.ndarray
    koseler_px: np.ndarray | None = None
    filizler: list[FilizGozlemi] | None = None   # None → otomatik tespit
    exif_var: bool | None = None
    kose_hassaslastir: bool = True


@dataclass
class FotoSonucu:
    """Bir fotoğrafın işlenme sonucu: kalite kontrolleri, kamera pozu, çekim geometrisi ve filizler."""
    ad: str
    genislik: int
    yukseklik: int
    kalite: KaliteSonucu
    olcume_katildi: bool = False
    koseler_px: list[list[float]] | None = None
    kose_kaymasi_px: list[float] | None = None
    geometri: dict | None = None
    otomatik_filizler: list[FilizGozlemi] = field(default_factory=list)
    kullanilan_filizler: list[FilizGozlemi] = field(default_factory=list)
    hata: str | None = None
    poz: Poz | None = None

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli (poz nesnesi hariç)."""
        return {
            "ad": self.ad, "genislik": self.genislik, "yukseklik": self.yukseklik,
            "kalite": self.kalite.sozluk(), "olcume_katildi": self.olcume_katildi,
            "koseler_px": self.koseler_px, "kose_kaymasi_px": self.kose_kaymasi_px,
            "geometri": self.geometri,
            "otomatik_filizler": [g.sozluk() for g in self.otomatik_filizler],
            "kullanilan_filizler": [g.sozluk() for g in self.kullanilan_filizler],
            "hata": self.hata,
        }


@dataclass
class KolonSonucu:
    """Bir kolonun ölçüm sonucu: filiz ölçümleri, hata payları, kararlar ve uyarılar."""
    kolon_kodu: str
    tarih: str
    surum: str
    ayarlar: Ayarlar
    kalibrasyon: dict
    fotolar: list[FotoSonucu]
    filizler: list[FilizOlcumu]
    belirsizlikler: list[FilizBelirsizligi]
    kararlar: list[FilizKarari]
    kolon_kontrolleri: list[Kontrol]
    gerekli_boy: dict
    kolon_karari: Karar
    uyarilar: list[str] = field(default_factory=list)

    def sozluk(self) -> dict:
        """JSON'a yazılabilir sözlük hâli (web arayüzü ve sonuc.json bunu kullanır)."""
        return {
            "kolon_kodu": self.kolon_kodu,
            "tarih": self.tarih,
            "surum": self.surum,
            "ayarlar": self.ayarlar.model_dump(mode="json"),
            "kalibrasyon": self.kalibrasyon,
            "fotolar": [f.sozluk() for f in self.fotolar],
            "filizler": [f.sozluk() for f in self.filizler],
            "belirsizlikler": [b.sozluk() for b in self.belirsizlikler],
            "kararlar": [k.sozluk() for k in self.kararlar],
            "kolon_kontrolleri": [k.sozluk() for k in self.kolon_kontrolleri],
            "gerekli_boy": self.gerekli_boy,
            "kolon_karari": self.kolon_karari.value,
            "uyarilar": self.uyarilar,
        }


class OlcumHatasi(Exception):
    """Ölçüm yapılamadığında (ör. hiçbir fotoğraf kontrolü geçemediğinde) fırlatılır."""


def fotografi_isle(foto: FotoGirdisi, ayarlar: Ayarlar, kalib: Kalibrasyon,
                   tespit: TespitAyarlari | None = None) -> FotoSonucu:
    """Tek fotoğraf: kalite, köşe hassaslaştırma, poz, çekim kontrolü ve (gerekirse) filiz tespiti."""
    h, w = foto.goruntu.shape[:2]
    kalite = goruntu_kalitesi(foto.goruntu, kalib, ayarlar.cekim, foto.exif_var)
    sonuc = FotoSonucu(ad=foto.ad, genislik=w, yukseklik=h, kalite=kalite)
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
    if foto.kose_hassaslastir:
        # Hassaslaştırılmış köşeler yalnızca dört noktanın bilinen dikdörtgenle uyumunu
        # (yeniden izdüşüm hatası) iyileştiriyorsa kullanılır: köşe yakınındaki filiz, gölge veya
        # kolon yan yüzü cornerSubPix'i yanlış kenara çekebilir.
        gri = cv2.cvtColor(foto.goruntu, cv2.COLOR_BGR2GRAY)
        hassas, kayma = kose_hassaslastir(gri, koseler)
        try:
            poz_h = poz_kestir(hassas, ayarlar.kolon.en_mm, ayarlar.kolon.boy_mm, k_uyumlu)
            if poz_h.yeniden_izdusum_px < 0.8 * poz.yeniden_izdusum_px:
                poz, koseler = poz_h, hassas
                sonuc.kose_kaymasi_px = [round(float(v), 2) for v in kayma]
            else:
                sonuc.kose_kaymasi_px = [0.0, 0.0, 0.0, 0.0]
        except GeometriHatasi:
            pass
    sonuc.koseler_px = koseler.round(2).tolist()
    sonuc.poz = poz
    g = cekim_geometrisi(poz)
    sonuc.geometri = {k: round(v, 3) for k, v in g.__dict__.items()}
    sonuc.geometri["yeniden_izdusum_px"] = round(poz.yeniden_izdusum_px, 3)
    cekim = cekim_kontrolu(foto.goruntu, poz, ayarlar.kolon.filiz_capi_mm, ayarlar.cekim)
    sonuc.kalite.kontroller.extend(cekim.kontroller)

    tespit = tespit or TespitAyarlari(arama_yuksekligi_mm=max(2500.0, 1.4 * gerekli_filiz_boyu(ayarlar).gerekli_boy_mm))
    if foto.filizler is None:
        sonuc.otomatik_filizler = filizleri_bul(foto.goruntu, poz, ayarlar.kolon.filiz_capi_mm, tespit).gozlemler
        sonuc.kullanilan_filizler = list(sonuc.otomatik_filizler)
    else:
        sonuc.kullanilan_filizler = list(foto.filizler)
    return sonuc


def kolonu_degerlendir(
    ayarlar: Ayarlar, kalib: Kalibrasyon, fotolar: list[FotoGirdisi], *,
    kalite_zorunlu: bool = True,
    belirsizlik: BelirsizlikAyarlari = BelirsizlikAyarlari(),
    tespit: TespitAyarlari | None = None,
    onceden_islenmis: list[FotoSonucu] | None = None,
) -> KolonSonucu:
    """Bir kolonun tüm fotoğraflarını değerlendirir ve filiz bazında karar tablosunu üretir.

    ``kalite_zorunlu=False`` ise çekim kontrolünden geçemeyen fotoğraflar da ölçüme katılır,
    fakat sonuç "geçersiz çekim" uyarısıyla işaretlenir (yalnızca gösterim/deneme amaçlı).
    """
    islenmis = onceden_islenmis or [fotografi_isle(f, ayarlar, kalib, tespit) for f in fotolar]
    uyarilar: list[str] = []
    kullanilan: list[FotoSonucu] = []
    for s in islenmis:
        if s.poz is None:
            uyarilar.append(f"{s.ad}: ölçüme katılmadı — {s.hata}")
            continue
        if not s.kalite.gecti:
            if kalite_zorunlu:
                uyarilar.append(f"{s.ad}: çekim kontrolünden geçemedi, ölçüme katılmadı. " + " ".join(s.kalite.mesajlar))
                continue
            uyarilar.append(f"{s.ad}: ÇEKİM KONTROLÜNDEN GEÇEMEDİ; sonuçlar yalnızca bilgi amaçlıdır. " + " ".join(s.kalite.mesajlar))
        if not s.kullanilan_filizler:
            uyarilar.append(f"{s.ad}: fotoğrafta filiz bulunamadı/işaretlenmedi.")
            continue
        kullanilan.append(s)
    for s in islenmis:
        s.olcume_katildi = s in kullanilan
    if kalib.kaynak == "yaklasik":
        uyarilar.append("Telefon dama tahtasıyla kalibre edilmedi (yaklaşık kalibrasyon); hata payları buna göre büyütüldü.")

    gb = gerekli_filiz_boyu(ayarlar)
    gb_sozluk = {"fyd_mpa": round(gb.fyd_mpa, 1), "fctd_mpa": gb.fctd_mpa, "lb_mm": round(gb.lb_mm, 1),
                 "l0_mm": round(gb.l0_mm, 1), "gerekli_boy_mm": round(gb.gerekli_boy_mm, 1), "aciklama": gb.aciklama}
    kal_sozluk = {"kaynak": kalib.kaynak, "aciklama": kalib.aciklama, "rms_piksel": kalib.rms_piksel,
                  "genislik": kalib.genislik, "yukseklik": kalib.yukseklik}

    if not kullanilan:
        return KolonSonucu(
            kolon_kodu=ayarlar.kolon.kolon_kodu, tarih=_dt.datetime.now().isoformat(timespec="seconds"),
            surum=__version__, ayarlar=ayarlar, kalibrasyon=kal_sozluk, fotolar=islenmis, filizler=[],
            belirsizlikler=[], kararlar=[], kolon_kontrolleri=kolon_kontrolleri(ayarlar, 0),
            gerekli_boy=gb_sozluk, kolon_karari=Karar.OLCULEMEDI,
            uyarilar=uyarilar + ["Ölçüm yapılamadı: geçerli fotoğraf yok. Çekim kılavuzuna göre yeniden çekin."],
        )

    pozlar = [s.poz for s in kullanilan]
    gozlemler = [s.kullanilan_filizler for s in kullanilan]
    olcum = kolonu_olc(pozlar, gozlemler)
    belirsiz = monte_carlo(pozlar, gozlemler, olcum.gruplar, belirsizlik)

    kr = ayarlar.kurallar
    kararlar = []
    for o, b in zip(olcum.filizler, belirsiz):
        kararlar.append(filiz_karari(
            ayarlar, o.no, o.boy_mm, o.kenar_a_mm, o.kenar_b_mm, o.egiklik,
            boy_hata_payi=hata_payi(b.boy_std_mm, kr.hata_payi_boy.deger, belirsizlik.kapsam_katsayisi),
            kenar_hata_payi=hata_payi(max(b.kenar_a_std_mm, b.kenar_b_std_mm), kr.hata_payi_kenar.deger,
                                      belirsizlik.kapsam_katsayisi),
            egiklik_hata_payi=max(0.02, belirsizlik.kapsam_katsayisi * (b.egiklik_std or 0.0)),
            egiklik_tam=o.egiklik_tam,
        ))
    kk = kolon_kontrolleri(ayarlar, len(olcum.filizler))
    kolon_karari = en_kotu([k.karar for k in kararlar] + [k.karar for k in kk])
    if any(not s.kalite.gecti for s in kullanilan):
        uyarilar.append("En az bir fotoğraf çekim kontrolünden geçemedi; karar geçerli bir saha kararı değildir.")
    if len(kullanilan) == 1:
        uyarilar.append("Tek fotoğrafla ölçüldü: eğiklik ölçülemez ve arkada kalan filizler görünmeyebilir.")

    return KolonSonucu(
        kolon_kodu=ayarlar.kolon.kolon_kodu, tarih=_dt.datetime.now().isoformat(timespec="seconds"),
        surum=__version__, ayarlar=ayarlar, kalibrasyon=kal_sozluk, fotolar=islenmis,
        filizler=olcum.filizler, belirsizlikler=belirsiz, kararlar=kararlar, kolon_kontrolleri=kk,
        gerekli_boy=gb_sozluk, kolon_karari=kolon_karari, uyarilar=uyarilar,
    )
