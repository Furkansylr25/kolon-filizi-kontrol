"""Otomatik filiz tespiti (detection modülü, 4. hafta). Yapay zekâ kullanılmaz.

Adımlar
-------
1. **Arama alanı:** Kamera pozu bilindiği için kolon üst yüzeyi ve üzerindeki filiz hacmi
   (yükseklik ``arama_yuksekligi_mm``) fotoğrafa izdüşürülür; yalnızca bu bölgede aranır.
2. **Ön işleme:** CLAHE [7] ile yerel kontrast artırılır, Canny [4] ile kenarlar bulunur.
3. **Çizgi bulma:** Olasılıksal Hough dönüşümü [6] ile düz çizgi parçaları çıkarılır.
4. **Doğrultu filtresi:** Düşey bir filizin görüntüsü, düşey doğruların kaçış noktasından geçer.
   Bu doğrultudan sapan çizgiler (iskele, kalıp, bina çizgileri) elenir.
5. **Çizgi birleştirme:** Aynı filizin iki kenarı ve kesik parçaları, kaçış noktası etrafındaki
   açıya göre gruplanır; grubun orta çizgisi filizin eksenidir.
6. **Taban ve uç:** Eksen üzerindeki en alt kenar noktası taban, en üst nokta uçtur. Taban
   ışını kolon üst düzlemini kolonun içinde kesmeli ve kolon kenarından en az birkaç mm içeride
   olmalıdır; aksi halde çizgi arka plana aittir.

Sonuç kullanıcıya gösterilir; yanlış, eksik veya fazla filizler arayüzden düzeltilir.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from filiz.geometry import GeometriHatasi, Poz
from filiz.measurement import FilizGozlemi, tek_gorunum


@dataclass(frozen=True)
class TespitAyarlari:
    """Otomatik filiz tespitinin ayarları (mm cinsinden sınırlar ve görüntü işleme eşikleri)."""
    arama_yuksekligi_mm: float = 2500.0
    aci_toleransi_derece: float = 8.0
    en_kucuk_parca_mm: float = 120.0     # Hough parçalarının en kısa boyu (mm karşılığı)
    en_kucuk_filiz_boyu_mm: float = 250.0
    kenardan_en_az_mm: float = 12.0      # filiz ekseni kolon kenarına bundan yakın olamaz
    tabandan_en_cok_bosluk_mm: float = 220.0  # parçaların en alt ucu tabana bu kadar yakın olmalı
    clahe_kirpma: float = 2.5
    # Paslı nervürlü çelik, tabanının oturduğu açık gri betondan ve gökyüzünden koyudur. Güneş
    # parlamasıyla filizlerin açık göründüğü özel durumlarda False yapılabilir.
    filiz_koyu: bool = True


@dataclass
class TespitSonucu:
    """Tespit sonucu: bulunan filizler ve elenen çizgi sayıları (rapor ve hata ayıklama için)."""
    gozlemler: list[FilizGozlemi]
    aday_parca_sayisi: int
    elenen_parca_sayisi: int
    olcek: float


def _kacis_noktasi(poz: Poz) -> np.ndarray:
    """Düşey doğruların kaçış noktası (bozulmasız piksel, homojen)."""
    yon = poz.R @ np.array([0.0, 0.0, float(poz.yukari)])
    v = poz.kalib.K @ yon
    return v


def _bozulmasiz(poz: Poz, px: np.ndarray) -> np.ndarray:
    """Fotoğraftaki (lens bozulmalı) pikselleri bozulmasız piksele çevirir."""
    return cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), poz.kalib.K, poz.kalib.bozulma,
                               P=poz.kalib.K).reshape(-1, 2)


def _bozulmali(poz: Poz, px: np.ndarray) -> np.ndarray:
    """Bozulmasız pikselleri tekrar bozulmalı piksele çevirir."""
    px = np.asarray(px, np.float64).reshape(-1, 2)
    K = poz.kalib.K
    n = np.column_stack([(px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(px))])
    out, _ = cv2.projectPoints(n.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, poz.kalib.bozulma)
    return out.reshape(-1, 2)


def _arama_maskesi(shape, poz: Poz, yukseklik: float, pay_px: int) -> np.ndarray:
    """Arama yapılacak bölge: kolon üstü + filiz hacmi; kolonun yan yüzleri çıkarılır."""
    W, D = poz.en, poz.boy
    noktalar = np.array([[x, y, z] for z in np.linspace(0, yukseklik, 6)
                         for x, y in ((0, 0), (W, 0), (W, D), (0, D))], float)
    try:
        px = poz.projekte(noktalar)
    except cv2.error:
        px = poz.projekte(noktalar[:4])
    maske = np.zeros(shape[:2], np.uint8)
    hull = cv2.convexHull(px.astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(maske, hull, 255)
    if pay_px > 0:
        maske = cv2.dilate(maske, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pay_px + 1, 2 * pay_px + 1)))
    # Kolonun yan yüzleri (üst yüzeyin altı) çıkarılır: kolonun düşey köşe kenarları filiz
    # doğrultusundadır ve öndeki filizlerle birleşip tabanı aşağı kaydırır. Yukarıdan bakan
    # kamerada filizler hiçbir zaman yan yüzlerin önünde görünmez.
    yan = np.zeros(shape[:2], np.uint8)
    alt_noktalar = np.array([[x, y, z] for z in (0.0, -max(W, D) * 4)
                             for x, y in ((0, 0), (W, 0), (W, D), (0, D))], float)
    try:
        ypx = poz.projekte(alt_noktalar)
        cv2.fillConvexPoly(yan, cv2.convexHull(ypx.astype(np.float32)).astype(np.int32), 255)
        ust = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(ust, poz.projekte(alt_noktalar[:4]).astype(np.int32), 255)
        maske[(yan > 0) & (ust == 0)] = 0
    except cv2.error:
        pass
    return maske


def _mm_basina_px(poz: Poz) -> float:
    """Kolon merkezinde, filizlerin orta yüksekliğinde 1 mm'nin yaklaşık piksel karşılığı."""
    M = np.array([[poz.en / 2, poz.boy / 2, 600.0]])
    return float(poz.kalib.K[0, 0] / poz.kamera_derinligi(M)[0])


def _kaydet(kayit: list | None, neden: str, gozlem: FilizGozlemi, parca: int) -> None:
    """Hata ayıklama kaydı istenmişse adayın kabul/ret nedenini ekler."""
    if kayit is not None:
        kayit.append({"neden": neden, "taban_px": gozlem.taban_px, "uc_px": gozlem.uc_px, "parca": parca})


@dataclass
class CizgiSonucu:
    """Arama alanında bulunan düz çizgi parçaları (fotoğraf koordinatında, bozulmalı piksel)."""

    uc1: np.ndarray            # (N, 2) parçaların bir ucu
    uc2: np.ndarray            # (N, 2) parçaların diğer ucu
    olcek: float               # hız için görüntünün küçültüldüğü oran
    beklenen_genislik: float   # filizin fotoğraftaki beklenen genişliği (piksel)
    gri: np.ndarray            # gri tonlu tam görüntü (sonraki adımlar kullanır)


def cizgileri_bul(img: np.ndarray, poz: Poz, cap_mm: float, ayar: TespitAyarlari = TespitAyarlari()) -> CizgiSonucu:
    """Tespitin ilk yarısı: arama alanı, CLAHE + Canny kenarları ve Hough ile düz çizgi parçaları.

    Kolonun üstü ve filiz hacmi dışındaki bölgeler (arka plan, kolonun yan yüzleri) aranmaz.
    Dönen parçalar henüz elenmemiştir; filiz olmayan çizgileri ``filizleri_bul`` ayıklar.
    """
    mm_px = _mm_basina_px(poz)
    beklenen_genislik = cap_mm * mm_px
    # Filiz en az ~7 piksel genişlikte kalacak şekilde küçült (hız için).
    olcek = float(np.clip(9.0 / max(beklenen_genislik, 1e-6), 0.25, 1.0))
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bos = CizgiSonucu(np.zeros((0, 2)), np.zeros((0, 2)), olcek, beklenen_genislik, gri)

    maske_tam = _arama_maskesi(gri.shape, poz, ayar.arama_yuksekligi_mm, int(3 * beklenen_genislik))
    ys, xs = np.nonzero(maske_tam)
    if len(xs) == 0:
        return bos
    # Yalnızca arama alanını kapsayan dikdörtgen işlenir.
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    kirp = gri[y0:y1, x0:x1]
    maske = maske_tam[y0:y1, x0:x1]
    if olcek < 1.0:
        kirp = cv2.resize(kirp, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        maske = cv2.resize(maske, (kirp.shape[1], kirp.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Yerel kontrastı artır (gölgeli bölgelerde de kenar çıksın), gürültüyü hafifçe yumuşat.
    clahe = cv2.createCLAHE(clipLimit=ayar.clahe_kirpma, tileGridSize=(8, 8))
    iyi = clahe.apply(kirp)
    iyi = cv2.GaussianBlur(iyi, (0, 0), 1.0)
    # Canny eşikleri görüntünün parlaklığına göre ayarlanır (karanlık/aydınlık fotoğraf).
    medyan = float(np.median(iyi[maske > 0])) if np.any(maske) else float(np.median(iyi))
    kenar = cv2.Canny(iyi, max(10, 0.4 * medyan), max(30, 1.0 * medyan), L2gradient=True)
    kenar[maske == 0] = 0

    # Olasılıksal Hough: en kısa parça ~120 mm'nin piksel karşılığı; aradaki kısa kopukluklar birleşir.
    w_olcekli = beklenen_genislik * olcek
    en_kisa = max(15, int(ayar.en_kucuk_parca_mm * mm_px * olcek))
    parcalar = cv2.HoughLinesP(kenar, 1, np.pi / 720, threshold=max(15, en_kisa // 2),
                               minLineLength=en_kisa, maxLineGap=max(4, int(2.5 * w_olcekli)))
    if parcalar is None:
        return bos
    parcalar = parcalar.reshape(-1, 4).astype(np.float64)
    # Küçültülmüş ve kırpılmış koordinatları tam fotoğraf koordinatına geri çevir.
    uc1 = parcalar[:, :2] / olcek + [x0, y0]
    uc2 = parcalar[:, 2:] / olcek + [x0, y0]
    return CizgiSonucu(uc1, uc2, olcek, beklenen_genislik, gri)


def filizleri_bul(img: np.ndarray, poz: Poz, cap_mm: float, ayar: TespitAyarlari = TespitAyarlari(),
                  kayit: list | None = None) -> TespitSonucu:
    """Fotoğraftaki filizleri bulur; her biri için taban ve uç pikseli döndürür.

    ``kayit`` verilirse her aday grubun kabul/ret nedeni eklenir (hata ayıklama ve rapor için).
    """
    c = cizgileri_bul(img, poz, cap_mm, ayar)
    olcek, beklenen_genislik, gri = c.olcek, c.beklenen_genislik, c.gri
    parca_sayisi = len(c.uc1)
    if parca_sayisi == 0:
        return TespitSonucu([], 0, 0, olcek)
    uc1, uc2 = c.uc1, c.uc2
    # Bozulmasız piksele çevir: düz çizgiler ancak lens bozulması giderilince düz kalır.
    u1 = _bozulmasiz(poz, uc1)
    u2 = _bozulmasiz(poz, uc2)

    V = _kacis_noktasi(poz)
    sonsuz = abs(V[2]) < 1e-9 * np.linalg.norm(V)
    Vp = V[:2] / V[2] if not sonsuz else None

    # Doğrultu filtresi: parça, düşey kaçış noktasından geçen doğrultuya yakın olmalı.
    # Her aday: (alt ve üst uç [bozulmasız], (alt, üst) uç [fotoğraf koordinatı]).
    adaylar = []
    tol = np.radians(ayar.aci_toleransi_derece)
    for a, b, da, db in zip(u1, u2, uc1, uc2):
        if not _aci_uygun(a, b, Vp, V, tol):
            continue
        # Filiz yukarı doğru: "üst" uç, dünyada Z artarken ilerlenen uçtur.
        yukari_yon = _yukari_goruntu_yonu(poz, (a + b) / 2)
        if (b - a) @ yukari_yon > 0:
            adaylar.append((a, b, (da, db)))
        else:
            adaylar.append((b, a, (db, da)))

    elenen = parca_sayisi - len(adaylar)
    if not adaylar:
        return TespitSonucu([], parca_sayisi, elenen, olcek)

    # Gruplama: parçaların kaçış noktası etrafındaki konumu (ortak yarıçaptaki yay uzunluğu).
    konumlar = []
    for alt, ust, _ in adaylar:
        konumlar.append(_cizgi_konumu(alt, ust, Vp, poz))
    konumlar = np.array(konumlar)
    sira = np.argsort(konumlar[:, 0])
    gruplar: list[list[int]] = []
    for i in sira:
        k = konumlar[i]
        if gruplar:
            son = gruplar[-1]
            bas = konumlar[son[0]]
            # Filizin iki kenarı arasındaki açı ≈ genişlik / r; ortak yarıçapta genişlik / (r/r0).
            if abs(k[0] - bas[0]) <= 1.25 * beklenen_genislik / max(k[1], 1e-9) + 2.0:
                son.append(i)
                continue
        gruplar.append([i])

    gri_f = cv2.GaussianBlur(gri, (0, 0), max(0.8, beklenen_genislik / 10)).astype(np.float32)
    # Kolon üst yüzeyinin fotoğraftaki dörtgeni (kenarları boyunca sık örneklenmiş, bozulmalı).
    W, D = poz.en, poz.boy
    cevre = np.array([[x, y, 0.0] for (xa, ya), (xb, yb) in (((0, 0), (W, 0)), ((W, 0), (W, D)), ((W, D), (0, D)), ((0, D), (0, 0)))
                      for x, y in zip(np.linspace(xa, xb, 10, endpoint=False), np.linspace(ya, yb, 10, endpoint=False))])
    ust_poligon = poz.projekte(cevre).astype(np.float32).reshape(-1, 1, 2)
    gozlemler: list[FilizGozlemi] = []
    for g in gruplar:
        d_alt = np.array([adaylar[i][2][0] for i in g])
        d_ust = np.array([adaylar[i][2][1] for i in g])
        uzunluklar = np.linalg.norm(d_ust - d_alt, axis=1)
        # Grubun ekseni: kenar parçalarının uzunluk ağırlıklı ortalama doğrusu.
        noktalar = np.vstack([d_alt, d_ust])
        agirlik = np.concatenate([uzunluklar, uzunluklar])
        merkez = (noktalar * agirlik[:, None]).sum(0) / agirlik.sum()
        yukari = _yukari_goruntu_yonu(poz, _bozulmasiz(poz, merkez[None])[0])
        en_uzun = int(np.argmax(uzunluklar))
        yon = d_ust[en_uzun] - d_alt[en_uzun]
        yon /= np.linalg.norm(yon)
        if yon @ yukari < 0:
            yon = -yon
        tler = (noktalar - merkez) @ yon
        profil = _profil_tara(gri_f, merkez, yon, beklenen_genislik, tler.min(), tler.max(), ust_poligon,
                              ayar.filiz_koyu)
        if profil is None:
            _kaydet(kayit, "karşıtlık yok", FilizGozlemi(tuple(merkez), tuple(merkez)), len(g))
            continue
        taban_px, uc_px, karsitlik = profil
        gozlem = FilizGozlemi(tuple(taban_px), tuple(uc_px), kaynak="otomatik",
                              guven=float(min(1.0, uzunluklar.sum() / max(1.0, np.linalg.norm(uc_px - taban_px)) / 2)))
        try:
            tg = tek_gorunum(poz, gozlem)
        except GeometriHatasi:
            _kaydet(kayit, "geometri", gozlem, len(g))
            continue
        B = tg.taban
        boy = float(np.linalg.norm(tg.uc - B))
        kenar_min = min(B[0], poz.en - B[0], B[1], poz.boy - B[1])
        if kenar_min < ayar.kenardan_en_az_mm:
            _kaydet(kayit, f"kenar {kenar_min:.0f} mm, taban {B[:2].round(0)}", gozlem, len(g))
            continue
        if not (ayar.en_kucuk_filiz_boyu_mm <= boy <= ayar.arama_yuksekligi_mm * 1.05):
            _kaydet(kayit, f"boy {boy:.0f} mm", gozlem, len(g))
            continue
        _kaydet(kayit, "kabul", gozlem, len(g))
        gozlemler.append(gozlem)

    gozlemler = _yinelenenleri_birlestir(poz, gozlemler, cap_mm)
    return TespitSonucu(gozlemler, parca_sayisi, elenen, olcek)


def _aci_uygun(a, b, Vp, V, tol) -> bool:
    """Çizgi parçası, düşey doğruların kaçış noktasına doğru mu uzanıyor? (filiz olabilir mi)"""
    orta = (a + b) / 2
    d = b - a
    L = np.linalg.norm(d)
    if L < 1e-6:
        return False
    beklenen = (Vp - orta) if Vp is not None else V[:2]
    cos = abs(d @ beklenen) / (L * np.linalg.norm(beklenen) + 1e-12)
    return bool(np.arccos(np.clip(cos, -1, 1)) <= tol)


def _ornekle(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Görüntüden ondalıklı koordinatlarda değer okur (dışarıda kalan noktalar NaN)."""
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))


def _profil_tara(gri: np.ndarray, merkez: np.ndarray, yon: np.ndarray, w: float, tmin: float, tmax: float,
                 ust_poligon: np.ndarray | None = None, filiz_koyu: bool = True):
    """Filiz ekseni boyunca "filiz ↔ çevresi" karşıtlığını tarayarak taban ve ucu bulur.

    1. Eksen, dik profillerde karşıtlığı en büyük yapan kaydırmayla filizin ortasına oturtulur.
    2. Kenar parçalarının kapsadığı bölümden başlanarak aşağı ve yukarı yürünür; karşıtlık
       filiz genişliğinden uzun bir süre eşiğin altında kalınca durulur. Son noktalar taban ve uçtur.
    """
    dik = np.array([-yon[1], yon[0]])
    w = max(w, 3.0)
    # 1) eksen ortalama
    ts = np.linspace(tmin, tmax, 12)
    kaydirmalar = np.arange(-1.2 * w, 1.2 * w + 0.01, max(0.5, w / 12))
    cekirdek = np.linspace(-w / 4, w / 4, 5)
    yan = np.concatenate([np.linspace(-1.5 * w, -0.9 * w, 4), np.linspace(0.9 * w, 1.5 * w, 4)])
    puan = []
    isaret = -1.0 if filiz_koyu else None
    for o in kaydirmalar:
        p = merkez + np.outer(ts, yon) + o * dik
        c = _ornekle(gri, (p[:, None, 0] + np.outer(np.ones(len(ts)), cekirdek) * dik[0]),
                     (p[:, None, 1] + np.outer(np.ones(len(ts)), cekirdek) * dik[1]))
        y_ = _ornekle(gri, (p[:, None, 0] + np.outer(np.ones(len(ts)), yan) * dik[0]),
                      (p[:, None, 1] + np.outer(np.ones(len(ts)), yan) * dik[1]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fark = np.nanmean(c, 1) - np.nanmean(y_, 1)
            # Koyu filiz varsayımında eksen, çevresinden en koyu olan konuma oturtulur.
            puan.append(np.nanmean(isaret * fark if isaret is not None else np.abs(fark)))
    puan = np.nan_to_num(np.array(puan))
    merkez = merkez + kaydirmalar[int(np.argmax(puan))] * dik

    # 2) eksen boyunca karşıtlık
    uzunluk = tmax - tmin
    t = np.arange(tmin - 0.8 * uzunluk - 5 * w, tmax + 0.5 * uzunluk + 5 * w, 1.0)
    p = merkez + np.outer(t, yon)
    c = _ornekle(gri, p[:, None, 0] + cekirdek[None] * dik[0], p[:, None, 1] + cekirdek[None] * dik[1])
    sol = _ornekle(gri, p[:, None, 0] + yan[None, :4] * dik[0], p[:, None, 1] + yan[None, :4] * dik[1])
    sag = _ornekle(gri, p[:, None, 0] + yan[None, 4:] * dik[0], p[:, None, 1] + yan[None, 4:] * dik[1])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cm = np.nanmean(c, 1)
        fark_sol = cm - np.nanmean(sol, 1)
        fark_sag = cm - np.nanmean(sag, 1)
    kapsanan = (t >= tmin) & (t <= tmax)
    if not np.any(kapsanan):
        return None
    # Filiz iki yanından da aynı yönde farklı olmalı (ikisinden de koyu ya da ikisinden de açık).
    # Tek yanlı fark beton kenarı/gölge sınırıdır; işareti rastgele değişen fark beton dokusudur.
    kutup = np.sign(np.nanmedian((fark_sol + fark_sag)[kapsanan]))
    if kutup == 0 or not np.isfinite(kutup):
        return None
    if filiz_koyu and kutup > 0:
        return None   # çevresinden açık şerit: iki filiz arasındaki boşluk veya arka plan
    k = np.nan_to_num(np.minimum(kutup * fark_sol, kutup * fark_sag), nan=0.0)
    referans = float(np.median(k[kapsanan]))
    if referans < 6:
        return None
    esik = max(5.0, 0.4 * referans)
    var = k >= esik
    # Beton üst yüzeyi üzerinde daha sıkı eşik: doku ve gölgeler tabanı aşağı uzatmasın.
    var_ic = k >= max(8.0, 0.6 * referans)
    # Filizin arkasından arka plan çizgileri geçebilir: kolon üst yüzeyinin dışında uzun boşluklar
    # hoş görülür. Üst yüzeyin içinde filizin arkasında yalnızca düz beton vardır; orada karşıtlık
    # kısa bir süre kaybolursa taban geçilmiş demektir.
    uzun_bosluk = max(3, int(round(2.0 * w)))
    kisa_bosluk = max(2, int(round(0.4 * w)))
    if ust_poligon is not None:
        icinde = np.array([cv2.pointPolygonTest(ust_poligon, (float(x), float(y)), False) >= 0 for x, y in p])
    else:
        icinde = np.zeros(len(t), bool)
    bas = int(np.argmax(np.where(kapsanan, k, -1)))

    def yuru(adim: int) -> int:
        """Eksen boyunca verilen yönde yürür; karşıtlık uzun süre kaybolunca son iyi noktayı döndürür."""
        i, son, eksik = bas, bas, 0
        while 0 <= i + adim < len(t):
            i += adim
            ic = adim < 0 and icinde[i]
            if (var_ic[i] if ic else var[i]):
                son, eksik = i, 0
            else:
                eksik += 1
                if eksik > (kisa_bosluk if ic else uzun_bosluk):
                    break
        return son

    def asagi_yuru() -> int:
        """Filizler kolon üst yüzeyinde başlar: yüzeye girene kadar (filiz arkadaki aynı tonda
        bir nesnenin önünden geçse bile) durulmaz; yüzeyin içinde karşıtlık kısa süre kaybolunca
        taban bulunmuş olur."""
        if not np.any(icinde[:bas + 1]):
            return yuru(-1)
        i, son, eksik, girdi = bas, bas, 0, bool(icinde[bas])
        while i - 1 >= 0:
            i -= 1
            if icinde[i]:
                girdi = True
            if not girdi:
                if var[i]:
                    son = i
                continue
            if var_ic[i] if icinde[i] else var[i]:
                son, eksik = i, 0
            else:
                eksik += 1
                if eksik > kisa_bosluk:
                    break
        return son

    alt_i, ust_i = asagi_yuru(), yuru(+1)
    # Kenar parçalarıyla tutarlılık: profil, arkadaki bir cisim yüzünden uzayabilir veya önden
    # geçen bir çizgi yüzünden erken kesilebilir. Uç, en üst kenar parçasından en çok 1w öteye
    # gidebilir ve ondan aşağıda kalamaz. Taban için profil esastır (Hough parçaları tabanın
    # altındaki gölge/doku kenarlarına uzayabilir); profil parçaların yarısından fazlasını
    # kesip atıyorsa ancak o zaman en alt parça kullanılır.
    t_alt = float(t[alt_i])
    t_ust = float(np.clip(t[ust_i], tmax, tmax + 1.0 * w))
    if t[ust_i] < tmax:
        # Profil, en üst Hough parçasından önce bitiyor: aradaki bölümde filiz karşıtlığı
        # çoğunlukla yoksa Hough parçası filizin ötesine (arkadaki bir çizgiye) uzamıştır.
        ara = (t > t[ust_i]) & (t <= tmax)
        if np.any(ara) and np.mean(var[ara]) < 0.35:
            t_ust = float(t[ust_i])
    if t_alt > tmin + 0.5 * (tmax - tmin):
        t_alt = tmin
    return merkez + t_alt * yon, merkez + t_ust * yon, referans


def _yukari_goruntu_yonu(poz: Poz, px_bozulmasiz: np.ndarray) -> np.ndarray:
    """Bozulmasız piksel konumunda, dünyada yukarı (Z+) hareketin görüntüdeki yönü."""
    V = _kacis_noktasi(poz)
    if abs(V[2]) < 1e-9:
        return V[:2] / np.linalg.norm(V[:2])
    Vp = V[:2] / V[2]
    yon = Vp - px_bozulmasiz
    # Kaçış noktası kameranın arkasındaysa (aşağı bakan kamera) yön ters çevrilir.
    if V[2] < 0:
        yon = -yon
    return yon / (np.linalg.norm(yon) + 1e-12)


def _cizgi_konumu(alt, ust, Vp, poz: Poz) -> tuple[float, float]:
    """Parça doğrusunun gruplama için konumu: (kaçış noktası etrafındaki yay uzunluğu, ölçek)."""
    orta = (alt + ust) / 2
    if Vp is None:
        V = _kacis_noktasi(poz)[:2]
        n = np.array([-V[1], V[0]]) / np.linalg.norm(V)
        return float(orta @ n), 1.0
    r = float(np.linalg.norm(orta - Vp))
    aci = float(np.arctan2(orta[0] - Vp[0], orta[1] - Vp[1]))
    # Yay uzunluğunu ortak bir yarıçapta (kolon üst yüzeyinin kaçış noktasına uzaklığı) ölç.
    kolon_px = _bozulmasiz(poz, poz.projekte(np.array([[poz.en / 2, poz.boy / 2, 0.0]])))[0]
    r0 = float(np.linalg.norm(kolon_px - Vp))
    return aci * r0, r / r0


def _yinelenenleri_birlestir(poz: Poz, gozlemler: list[FilizGozlemi], cap_mm: float) -> list[FilizGozlemi]:
    """Tabanları birbirine 2,5 çaptan yakın olan iki tespit aynı filizdir; uzun olanı kalır."""
    if len(gozlemler) < 2:
        return gozlemler
    tg = [tek_gorunum(poz, g) for g in gozlemler]
    boylar = [float(np.linalg.norm(t.uc - t.taban)) for t in tg]
    sira = np.argsort(boylar)[::-1]
    kalan: list[int] = []
    for i in sira:
        if all(np.linalg.norm(tg[i].taban[:2] - tg[j].taban[:2]) > 2.5 * cap_mm for j in kalan):
            kalan.append(i)
    return [gozlemler[i] for i in sorted(kalan)]
