"""Gerçek değerleri bilinen sentetik test verisi (2. hafta: "bilinen sentetik sahne").

Şantiyeye erişim kısıtlı olduğunda yöntemin doğruluğu, her ölçüsü bilinen yapay sahnelerle
ölçülür. Bu modül:

* telefon kamerası gibi davranan bir kamera (iç parametreler + lens bozulması),
* dama tahtası kalibrasyon fotoğrafları,
* kolon üst yüzeyi, yan yüzleri, arka plandaki iskele/bina çizgileri ve nervürlü filizlerden
  oluşan şantiye sahnesi

üretir. Her görüntünün yanında gerçek değerler (köşe pikselleri, filiz taban/uç pikselleri ve
milimetre ölçüleri) döner; değerlendirme modülü sistem sonucunu bunlarla karşılaştırır.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from filiz.calibration import Kalibrasyon, odak_35mm_den_K

YUKARI = np.array([0.0, 0.0, 1.0])


def telefon_kamerasi(genislik: int = 3000, yukseklik: int = 4000, odak_35mm: float = 26.0,
                     bozulma: tuple[float, ...] = (0.08, -0.15, 0.0005, -0.0004, 0.05)) -> Kalibrasyon:
    """Gerçek bir telefona benzeyen sentetik kamera (odak, optik merkez kayması, lens bozulması)."""
    K = odak_35mm_den_K(genislik, yukseklik, odak_35mm)
    K[0, 2] += 9.0   # gerçek telefonlarda optik merkez tam ortada olmaz
    K[1, 2] -= 6.0
    return Kalibrasyon(K=K, bozulma=np.array(bozulma, float), genislik=genislik, yukseklik=yukseklik,
                       kaynak="sentetik", aciklama="Sentetik telefon kamerası (gerçek parametreler)")


def bak(C: np.ndarray, hedef: np.ndarray, yuvarlanma_derece: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Kamera merkezinden hedefe bakan kamera için (rvec, tvec); dünya Z ekseni yukarı."""
    ileri = hedef - C
    ileri /= np.linalg.norm(ileri)
    sag = np.cross(ileri, YUKARI)
    sag /= np.linalg.norm(sag)
    asagi = np.cross(ileri, sag)
    R = np.vstack([sag, asagi, ileri])
    if yuvarlanma_derece:
        a = np.radians(yuvarlanma_derece)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        R = Rz @ R
    t = -R @ C
    return cv2.Rodrigues(R)[0].reshape(3), t


def projekte(P: np.ndarray, rvec, tvec, kalib: Kalibrasyon, bozulmali: bool = True) -> np.ndarray:
    """3B noktaları (mm) fotoğraf piksellerine izdüşürür."""
    d = kalib.bozulma if bozulmali else np.zeros(5)
    px, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), rvec, tvec, kalib.K, d)
    return px.reshape(-1, 2)


def derinlik(P: np.ndarray, rvec, tvec) -> np.ndarray:
    """Noktaların kameraya göre derinliği (mm)."""
    R = cv2.Rodrigues(np.asarray(rvec, float))[0]
    return (np.atleast_2d(P) @ R.T + np.asarray(tvec).reshape(1, 3))[:, 2]


def bozulma_uygula(ideal: np.ndarray, kalib: Kalibrasyon, adim: int = 16) -> np.ndarray:
    """İdeal (iğne deliği) görüntüyü lens bozulmalı görüntüye çevirir."""
    h, w = ideal.shape[:2]
    xs = np.arange(0, w + adim, adim, dtype=np.float32)
    ys = np.arange(0, h + adim, adim, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, kalib.K, kalib.bozulma, P=kalib.K).reshape(gy.shape + (2,))
    # Kaba ızgaradaki eşlemeyi tam çözünürlüğe çift doğrusal aradeğerleme ile genişlet.
    kx = np.arange(w, dtype=np.float32) / adim
    ky = np.arange(h, dtype=np.float32) / adim
    mx = cv2.remap(und[..., 0].astype(np.float32), np.tile(kx, (h, 1)), np.tile(ky[:, None], (1, w)), cv2.INTER_LINEAR)
    my = cv2.remap(und[..., 1].astype(np.float32), np.tile(kx, (h, 1)), np.tile(ky[:, None], (1, w)), cv2.INTER_LINEAR)
    return cv2.remap(ideal, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------------------------
# Dama tahtası
# --------------------------------------------------------------------------------------------

def dama_fotograflari(kalib: Kalibrasyon, adet: int = 12, desen: tuple[int, int] = (9, 6), kare_mm: float = 25.0,
                      tohum: int = 1) -> list[np.ndarray]:
    """Kalibrasyon için farklı açılardan çekilmiş dama tahtası fotoğrafları."""
    rng = np.random.default_rng(tohum)
    nx, ny = desen[0] + 1, desen[1] + 1
    piksel_mm = 4
    kenar = 2 * kare_mm
    tw, th = int((nx * kare_mm + 2 * kenar) * piksel_mm), int((ny * kare_mm + 2 * kenar) * piksel_mm)
    doku = np.full((th, tw), 245, np.uint8)
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2 == 0:
                x0 = int((kenar + i * kare_mm) * piksel_mm)
                y0 = int((kenar + j * kare_mm) * piksel_mm)
                kp = int(round(kare_mm * piksel_mm))
                doku[y0:y0 + kp, x0:x0 + kp] = 20
    # Desen iç köşesi (0,0) dünya orijininde olacak şekilde doku köşeleri:
    ox, oy = kenar + kare_mm, kenar + kare_mm
    dunya_kose = np.array([[-ox, -oy, 0], [tw / piksel_mm - ox, -oy, 0],
                           [tw / piksel_mm - ox, th / piksel_mm - oy, 0], [-ox, th / piksel_mm - oy, 0]], float)
    doku_kose = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32)
    merkez = np.array([desen[0] * kare_mm / 2, desen[1] * kare_mm / 2, 0.0])
    fotolar = []
    while len(fotolar) < adet:
        uzak = rng.uniform(380, 650)
        egim = np.radians(rng.uniform(0, 40))
        az = rng.uniform(0, 2 * np.pi)
        C = merkez + uzak * np.array([np.sin(egim) * np.cos(az), np.sin(egim) * np.sin(az), -np.cos(egim)])
        hedef = merkez + np.array([rng.uniform(-40, 40), rng.uniform(-40, 40), 0])
        rvec, tvec = _bak_genel(C, hedef, rng.uniform(-30, 30))
        px = projekte(dunya_kose, rvec, tvec, kalib, bozulmali=False).astype(np.float32)
        H = cv2.getPerspectiveTransform(doku_kose, px)
        ideal = cv2.warpPerspective(doku, H, (kalib.genislik, kalib.yukseklik), borderValue=140)
        img = bozulma_uygula(ideal, kalib)
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        ic = projekte(np.array([[0, 0, 0], [desen[0] * kare_mm, desen[1] * kare_mm, 0]]), rvec, tvec, kalib)
        if np.all((ic > 30) & (ic < [kalib.genislik - 30, kalib.yukseklik - 30])):
            fotolar.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return fotolar


def _bak_genel(C, hedef, yuvarlanma):
    """Kameranın C noktasından hedefe bakması için dönme (rvec) ve öteleme (tvec)."""
    ileri = hedef - C
    ileri /= np.linalg.norm(ileri)
    yardimci = np.array([0.0, 1.0, 0.0]) if abs(ileri[1]) < 0.9 else np.array([1.0, 0, 0])
    sag = np.cross(yardimci, ileri)
    sag /= np.linalg.norm(sag)
    asagi = np.cross(ileri, sag)
    R = np.vstack([sag, asagi, ileri])
    a = np.radians(yuvarlanma)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R = Rz @ R
    return cv2.Rodrigues(R)[0].reshape(3), -R @ C


# --------------------------------------------------------------------------------------------
# Kolon sahnesi
# --------------------------------------------------------------------------------------------

@dataclass
class SentetikFiliz:
    """Ölçüleri bilinen sentetik filiz (konum, boy, eğim)."""
    x: float
    y: float
    boy: float           # betondan uca gerçek uzunluk (mm)
    egim_x: float = 0.0  # yatay sapma / düşey (oran)
    egim_y: float = 0.0
    cap: float = 16.0

    @property
    def taban(self) -> np.ndarray:
        """Filizin betondan çıktığı nokta (mm, Z = 0)."""
        return np.array([self.x, self.y, 0.0])

    @property
    def uc(self) -> np.ndarray:
        """Filizin uç noktası (eğim dahil)."""
        d = np.array([self.egim_x, self.egim_y, 1.0])
        return self.taban + self.boy * d / np.linalg.norm(d)

    @property
    def egiklik(self) -> float:
        """Toplam eğiklik oranı (yatay sapma / düşey)."""
        return float(np.hypot(self.egim_x, self.egim_y))


@dataclass
class SentetikKolon:
    """Ölçüleri ve filizleri bilinen sentetik kolon."""
    kod: str
    en: float
    boy: float
    filizler: list[SentetikFiliz]
    paspayi: float = 25.0
    etriye: float = 10.0


def filiz_yerlesimi(en: float, boy: float, adet: int, cap: float, paspayi: float = 25.0, etriye: float = 10.0) -> list[tuple[float, float]]:
    """Statik projelerdeki gibi: dört köşe + kenarlara eşit aralıklı filizler (plan koordinatı)."""
    e = paspayi + etriye + cap / 2
    x0, x1, y0, y1 = e, en - e, e, boy - e
    koseler = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    kalan = adet - 4
    if kalan <= 0:
        return koseler[:adet]
    uzun_x = (x1 - x0) >= (y1 - y0)
    # kenar başına ara filiz sayısı (uzun kenarlara öncelik)
    ara = [0, 0, 0, 0]  # alt (y0), sağ (x1), üst (y1), sol (x0)
    sira = [0, 2, 1, 3] if uzun_x else [1, 3, 0, 2]
    i = 0
    while kalan > 0:
        ara[sira[i % 4]] += 1
        kalan -= 1
        i += 1
    noktalar = []
    for k in range(4):
        a = koseler[k]
        b = koseler[(k + 1) % 4]
        noktalar.append(a)
        for j in range(1, ara[k] + 1):
            t = j / (ara[k] + 1)
            noktalar.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return noktalar


@dataclass
class SentetikFoto:
    """Üretilen fotoğraf ve doğru cevapları (köşe ve filiz pikselleri)."""
    goruntu: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    koseler_px: np.ndarray                  # gerçek köşe pikselleri (4×2)
    filiz_px: list[tuple[np.ndarray, np.ndarray]]  # her filiz için (taban_px, uc_px)
    gorunur: list[bool]                     # filiz kadrajda ve başka filizin arkasında değil mi
    kosul: dict = field(default_factory=dict)


def _doku(rng, h, w, ort, sapma, olcek=6):
    """Beton gibi görünen rastgele doku (kaba + ince gürültü)."""
    kucuk = rng.normal(0, 1, (max(2, h // olcek), max(2, w // olcek))).astype(np.float32)
    buyuk = cv2.resize(kucuk, (w, h), interpolation=cv2.INTER_CUBIC)
    ince = rng.normal(0, 1, (h, w)).astype(np.float32)
    return ort + sapma * (0.7 * buyuk + 0.3 * ince)


def _arka_plan(rng, h, w):
    """Gökyüzü + uzak binalar + iskele borusu gibi çizgilerle karışık arka plan."""
    img = np.zeros((h, w, 3), np.float32)
    ufuk = int(h * rng.uniform(0.25, 0.4))
    gok = np.linspace(1, 0, ufuk)[:, None, None]
    img[:ufuk] = (np.array([235, 190, 140]) * gok + np.array([250, 225, 200]) * (1 - gok))
    zemin = _doku(rng, h - ufuk, w, 1.0, 0.08, 12)[..., None]
    img[ufuk:] = np.array([150, 160, 165]) * zemin
    # uzak binalar
    for _ in range(rng.integers(6, 14)):
        bw, bh = int(rng.uniform(0.05, 0.15) * w), int(rng.uniform(0.04, 0.12) * h)
        x = int(rng.uniform(0, w - bw))
        renk = rng.uniform(120, 230, 3)
        cv2.rectangle(img, (x, ufuk - bh), (x + bw, ufuk + 5), renk.tolist(), -1)
        for k in range(1, 6):
            cv2.line(img, (x, ufuk - bh + k * bh // 6), (x + bw, ufuk - bh + k * bh // 6), (renk * 0.7).tolist(), max(1, w // 1500))
    # iskele boruları ve kalıp tahtaları (dikey ve yatay çizgiler, filizlere benzeyen yanıltıcılar)
    for _ in range(rng.integers(8, 20)):
        x = int(rng.uniform(0, w))
        kal = int(rng.uniform(0.004, 0.012) * w)
        y0 = int(rng.uniform(ufuk * 0.6, h))
        y1 = int(rng.uniform(0, y0))
        cv2.line(img, (x, y0), (x + int(rng.normal(0, 0.03 * w)), y1), rng.uniform(40, 120, 3).tolist(), kal)
    for _ in range(rng.integers(5, 15)):
        y = int(rng.uniform(ufuk, h))
        cv2.line(img, (0, y), (w, y + int(rng.normal(0, 0.05 * h))), rng.uniform(60, 140, 3).tolist(), int(rng.uniform(0.002, 0.008) * w))
    return img


def kolon_fotografi(
    kolon: SentetikKolon, kalib: Kalibrasyon, yatay_m: float, yukseklik_m: float, azimut_derece: float,
    tohum: int = 0, hedef_yukseklik_mm: float = 550, yuvarlanma_derece: float = 0.0,
    bulaniklik: float = 0.9, gurultu: float = 4.0, gunes: bool = False,
) -> SentetikFoto:
    """Kolon sahnesini verilen konumdan çeker.

    ``azimut_derece``: kameranın kolon merkezine göre yatay yönü (0° = +X ekseni).
    """
    rng = np.random.default_rng(tohum)
    W, D = kolon.en, kolon.boy
    M = np.array([W / 2, D / 2, 0.0])
    a = np.radians(azimut_derece)
    C = M + np.array([yatay_m * 1000 * np.cos(a), yatay_m * 1000 * np.sin(a), yukseklik_m * 1000])
    hedef = M + np.array([0, 0, hedef_yukseklik_mm])
    rvec, tvec = bak(C, hedef, yuvarlanma_derece)
    h, w = kalib.yukseklik, kalib.genislik

    img = _arka_plan(rng, h, w)

    def P(pts):
        """Noktaları bu fotoğrafın kamerasıyla (bozulmasız) izdüşürür."""
        return projekte(np.asarray(pts, float), rvec, tvec, kalib, bozulmali=False)

    # Kolonun yan yüzleri (betondan aşağı 3 m) — kameraya bakan yüzler.
    alt = -3000.0
    ust = [(0, 0), (W, 0), (W, D), (0, D)]
    for i in range(4):
        (x0, y0), (x1, y1) = ust[i], ust[(i + 1) % 4]
        normal = np.array([y1 - y0, -(x1 - x0), 0.0])
        orta = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
        if normal @ (C - orta) <= 0:
            continue
        poly = P([[x0, y0, 0], [x1, y1, 0], [x1, y1, alt], [x0, y0, alt]]).astype(np.int32)
        ton = 150 + 30 * abs(np.cos(np.arctan2(normal[1], normal[0]) - 0.6))
        cv2.fillConvexPoly(img, poly, (ton * 0.95, ton, ton * 1.02))

    # Üst yüzey (beton dokusu)
    ust_px = P([[x, y, 0] for x, y in ust]).astype(np.float32)
    maske = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(maske, ust_px.astype(np.int32), 1)
    beton = _doku(rng, h, w, 205, 18, 4)
    for c, k in enumerate((0.97, 1.0, 1.02)):
        img[..., c] = np.where(maske > 0, beton * k, img[..., c])
    # beton üstündeki küçük kırıntılar/lekeler
    ys, xs = np.nonzero(maske)
    if len(xs):
        for _ in range(60):
            i = rng.integers(len(xs))
            r = int(rng.uniform(1, 5) * w / 3000)
            cv2.circle(img, (int(xs[i]), int(ys[i])), r, (rng.uniform(120, 180),) * 3, -1)

    # Filizler: uzaktan yakına çizilir (yakındaki arkadakini örter).
    sira = sorted(range(len(kolon.filizler)), key=lambda i: -derinlik(kolon.filizler[i].taban, rvec, tvec)[0])
    for i in sira:
        f = kolon.filizler[i]
        n_parca = 24
        ts = np.linspace(0, 1, n_parca + 1)
        noktalar = np.array([f.taban + t * (f.uc - f.taban) for t in ts])
        px = P(noktalar)
        dz = derinlik(noktalar, rvec, tvec)
        yari = kalib.K[0, 0] * f.cap / 2 / dz
        for k in range(n_parca):
            p0, p1 = px[k], px[k + 1]
            yon = p1 - p0
            yon /= np.linalg.norm(yon) + 1e-9
            dik = np.array([-yon[1], yon[0]])
            r0, r1 = yari[k], yari[k + 1]
            # gövde (pas rengi), sol kenarda parlama, sağda gölge
            gov = np.array([p0 + dik * r0, p1 + dik * r1, p1 - dik * r1, p0 - dik * r0])
            cv2.fillConvexPoly(img, np.round(gov * 4).astype(np.int32), (45, 65, 105), lineType=cv2.LINE_AA, shift=2)
            par = np.array([p0 + dik * r0 * 0.6, p1 + dik * r1 * 0.6, p1 + dik * r1 * 0.1, p0 + dik * r0 * 0.1])
            cv2.fillConvexPoly(img, np.round(par * 4).astype(np.int32), (75, 100, 140), lineType=cv2.LINE_AA, shift=2)
            # nervürler
            for t in np.linspace(0, 1, 4, endpoint=False):
                q = p0 + t * (p1 - p0)
                r = r0 + t * (r1 - r0)
                cv2.line(img, tuple(np.round((q + dik * r) * 4).astype(int)), tuple(np.round((q - dik * r + yon * r) * 4).astype(int)),
                         (35, 50, 80), max(1, int(r / 3)), cv2.LINE_AA, shift=2)
        if gunes:  # betona düşen gölge
            golge = P([f.taban, f.taban + np.array([300, -200, 0])])
            cv2.line(img, tuple(golge[0].astype(int)), tuple(golge[1].astype(int)), (120, 120, 125), max(1, int(yari[0])))

    img = np.clip(img, 0, 255).astype(np.uint8)
    img = bozulma_uygula(img, kalib)
    if bulaniklik > 0:
        img = cv2.GaussianBlur(img, (0, 0), bulaniklik)
    img = np.clip(img.astype(np.float32) + rng.normal(0, gurultu, img.shape), 0, 255).astype(np.uint8)
    ok, kod = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    img = cv2.imdecode(kod, cv2.IMREAD_COLOR)

    koseler = projekte(np.array([[x, y, 0] for x, y in ust], float), rvec, tvec, kalib)
    filiz_px, gorunur = [], []
    for i, f in enumerate(kolon.filizler):
        tb, uc = projekte(np.array([f.taban, f.uc]), rvec, tvec, kalib)
        filiz_px.append((tb, uc))
        kadrajda = all(0 <= p[0] < w and 0 <= p[1] < h for p in (tb, uc))
        # Başka bir filiz kameraya daha yakın ve görüntüde tabana çok yakınsa → örtülmüş say.
        ortulu = False
        d_i = derinlik(f.taban, rvec, tvec)[0]
        for j, g in enumerate(kolon.filizler):
            if j == i:
                continue
            if derinlik(g.taban, rvec, tvec)[0] < d_i:
                gb, gu = projekte(np.array([g.taban, g.uc]), rvec, tvec, kalib)
                # tabanın, öndeki filizin çizgisine uzaklığı
                v = gu - gb
                t = np.clip((tb - gb) @ v / (v @ v), 0, 1)
                if np.linalg.norm(tb - (gb + t * v)) < kalib.K[0, 0] * g.cap / d_i * 1.2:
                    ortulu = True
        gorunur.append(kadrajda and not ortulu)

    return SentetikFoto(
        goruntu=img, rvec=rvec, tvec=tvec, koseler_px=koseler, filiz_px=filiz_px, gorunur=gorunur,
        kosul={"yatay_m": yatay_m, "yukseklik_m": yukseklik_m, "azimut_derece": azimut_derece},
    )
