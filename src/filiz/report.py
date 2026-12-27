"""PDF rapor ve işaretli görsel (report modülü, 6. hafta).

Rapor; numaralandırılmış filizli görseli, ölçüm tablosunu, kararları, çekim kontrolünü ve
kullanılan kural sürümünü kaynaklarıyla birlikte içerir (rapor 5.1, adım 10).
Türkçe karakterler için bir TrueType yazı tipi kullanılır: önce ``src/filiz/fonts`` klasörü
(ör. DejaVuSans.ttf), yoksa Windows yazı tipleri (Arial, Segoe UI, Calibri) denenir.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

from filiz.boru_hatti import FotoSonucu, KolonSonucu
from filiz.rules import Karar

RENK_BGR = {
    Karar.UYGUN: (60, 160, 40),
    Karar.SUPHELI: (0, 170, 240),
    Karar.UYGUN_DEGIL: (40, 40, 220),
    Karar.OLCULEMEDI: (150, 150, 150),
}
RENK_HEX = {Karar.UYGUN: "#2E8B3C", Karar.SUPHELI: "#E6A100", Karar.UYGUN_DEGIL: "#D62828", Karar.OLCULEMEDI: "#8A8A8A"}


def isaretli_gorsel(img: np.ndarray, foto: FotoSonucu, sonuc: KolonSonucu | None = None,
                    foto_sirasi: int | None = None, en_buyuk_kenar: int = 1800,
                    kalinlik: int | None = None) -> np.ndarray:
    """Köşeler, filiz eksenleri ve numaraları çizilmiş görsel (karar rengine göre)."""
    olcek = min(1.0, en_buyuk_kenar / max(img.shape[:2]))
    vis = cv2.resize(img, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA) if olcek < 1 else img.copy()
    kalin = kalinlik or max(2, int(round(max(vis.shape[:2]) / 600)))
    yazi = max(0.6, max(vis.shape[:2]) / 1500) if kalinlik is None else max(0.5, kalinlik / 3)

    if foto.koseler_px:
        k = (np.array(foto.koseler_px) * olcek).astype(np.int32)
        cv2.polylines(vis, [k], True, (255, 200, 0), kalin, cv2.LINE_AA)
        for i, p in enumerate(k):
            cv2.circle(vis, tuple(p), kalin * 3, (255, 200, 0), -1, cv2.LINE_AA)
            _etiket(vis, f"K{i + 1}", tuple(p + np.array([kalin * 4, -kalin * 4])), yazi * 0.8, (255, 200, 0))

    # Gözlem → filiz numarası/karar eşlemesi
    eslesme: dict[int, tuple[int, Karar]] = {}
    if sonuc is not None and foto_sirasi is not None:
        for f, kr in zip(sonuc.filizler, sonuc.kararlar):
            for fi, gi in f.gozlemler:
                if fi == foto_sirasi:
                    eslesme[gi] = (f.no, kr.karar)
    for gi, g in enumerate(foto.kullanilan_filizler):
        no, karar = eslesme.get(gi, (None, Karar.OLCULEMEDI))
        renk = RENK_BGR[karar]
        a = (np.array(g.taban_px) * olcek).astype(int)
        b = (np.array(g.uc_px) * olcek).astype(int)
        cv2.line(vis, tuple(a), tuple(b), renk, kalin, cv2.LINE_AA)
        cv2.circle(vis, tuple(a), kalin * 2, renk, -1, cv2.LINE_AA)
        cv2.circle(vis, tuple(b), kalin * 2, renk, kalin, cv2.LINE_AA)
        if no is not None:
            _etiket(vis, str(no), tuple(b + np.array([-kalin * 4, -kalin * 5])), yazi, renk)
    return vis


def _etiket(img, metin, konum, olcek, renk):
    """Görselin üzerine siyah kenarlı, okunaklı yazı çizer."""
    kal = max(1, int(round(olcek * 2)))
    cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), kal + 3, cv2.LINE_AA)
    cv2.putText(img, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kal, cv2.LINE_AA)


# ----------------------------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------------------------

_YAZI_TIPI_ADAYLARI = [
    (Path(__file__).parent / "fonts" / "DejaVuSans.ttf", Path(__file__).parent / "fonts" / "DejaVuSans-Bold.ttf"),
    (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
    (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/segoeuib.ttf")),
    (Path("C:/Windows/Fonts/calibri.ttf"), Path("C:/Windows/Fonts/calibrib.ttf")),
    (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
]


def _yazi_tipi_kaydet() -> tuple[str, str]:
    """PDF için Türkçe karakter destekleyen bir TrueType yazı tipini kaydeder."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "FilizNormal" in pdfmetrics.getRegisteredFontNames():
        return "FilizNormal", "FilizKalin"
    for normal, kalin in _YAZI_TIPI_ADAYLARI:
        if normal.exists():
            pdfmetrics.registerFont(TTFont("FilizNormal", str(normal)))
            pdfmetrics.registerFont(TTFont("FilizKalin", str(kalin if kalin.exists() else normal)))
            return "FilizNormal", "FilizKalin"
    # Son çare: Türkçe karakterlerin bir kısmı görünmeyebilir.
    return "Helvetica", "Helvetica-Bold"


def _sayi(v: float | None, basamak: int = 0) -> str:
    """Sayıyı Türkçe biçimde yazar (binlik nokta, ondalık virgül); değer yoksa "—"."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    metin = f"{v:,.{basamak}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return metin


def dama_sablonu_pdf(yol: str | Path | None, desen: tuple[int, int] = (9, 6), kare_mm: float = 25.0) -> bytes:
    """Kalibrasyon için yazdırılacak dama tahtası (A4 yatay, %100 ölçekle yazdırılmalı)."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas as rl_canvas

    normal, kalin = _yazi_tipi_kaydet()
    tampon = io.BytesIO()
    G, Y = landscape(A4)
    c = rl_canvas.Canvas(tampon, pagesize=(G, Y))
    nx, ny = desen[0] + 1, desen[1] + 1
    kare = kare_mm * mm
    x0 = (G - nx * kare) / 2
    y0 = (Y - ny * kare) / 2
    for i in range(nx):
        for j in range(ny):
            if (i + j) % 2 == 0:
                c.rect(x0 + i * kare, y0 + j * kare, kare, kare, stroke=0, fill=1)
    c.setFont(normal, 8)
    c.drawString(x0, y0 - 6 * mm, f"Dama tahtası {nx}×{ny} kare, iç köşe {desen[0]}×{desen[1]}, kare kenarı {kare_mm:g} mm. "
                                  "Yazdırırken 'gerçek boyut / %100' seçin ve bir kareyi cetvelle kontrol edin.")
    c.drawString(x0, y0 - 10 * mm, "Kağıdı düz bir yüzeye yapıştırın; aynı telefonun ana (1x) kamerasıyla 10–15 farklı açıdan çekin.")
    c.showPage()
    c.save()
    veri = tampon.getvalue()
    if yol is not None:
        Path(yol).write_bytes(veri)
    return veri


def pdf_rapor_yaz(sonuc: KolonSonucu, goruntuler: list[np.ndarray | None], yol: str | Path | None = None) -> bytes:
    """Kolon sonucunu PDF rapora yazar; ``yol`` verilirse dosyaya da kaydeder. PDF baytlarını döndürür."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    normal, kalin = _yazi_tipi_kaydet()
    st = {
        "baslik": ParagraphStyle("b", fontName=kalin, fontSize=16, leading=20, spaceAfter=4),
        "alt": ParagraphStyle("a", fontName=normal, fontSize=9, leading=12, textColor=colors.HexColor("#555555")),
        "h2": ParagraphStyle("h2", fontName=kalin, fontSize=12, leading=15, spaceBefore=10, spaceAfter=4),
        "p": ParagraphStyle("p", fontName=normal, fontSize=9, leading=12),
        "kucuk": ParagraphStyle("k", fontName=normal, fontSize=7.5, leading=9.5),
        "hucre": ParagraphStyle("h", fontName=normal, fontSize=8, leading=10),
        "karar": ParagraphStyle("kr", fontName=kalin, fontSize=15, leading=19, alignment=TA_CENTER, textColor=colors.white),
    }

    def tablo(veri, sutunlar, baslik_satiri=True, renkler=None):
        """Rapordaki tabloların ortak biçimi (ızgara, başlık satırı, karar renkleri)."""
        veri = [[c if not isinstance(c, str) else Paragraph(c, st["hucre"]) for c in satir] for satir in veri]
        t = Table(veri, colWidths=sutunlar, repeatRows=1 if baslik_satiri else 0)
        stil = [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]
        if baslik_satiri:
            stil.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8ECF1")))
        for (r, c, renk) in (renkler or []):
            stil.append(("BACKGROUND", (c, r), (c, r), colors.HexColor(renk)))
        t.setStyle(TableStyle(stil))
        return t

    hikaye = []
    k = sonuc.ayarlar.kolon
    hikaye.append(Paragraph(f"Kolon Filizi Kalite Kontrol Raporu — {k.kolon_kodu}", st["baslik"]))
    hikaye.append(Paragraph(
        f"Tarih: {sonuc.tarih.replace('T', ' ')} · Yazılım sürümü: {sonuc.surum} · Kurallar: "
        f"{sonuc.ayarlar.kurallar.yonetmelik_surumu}", st["alt"]))
    hikaye.append(Spacer(1, 6))

    karar_tablo = Table([[Paragraph(f"Kolon sonucu: {sonuc.kolon_karari.buyuk_etiket}", st["karar"])]],
                        colWidths=[180 * mm])
    karar_tablo.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(RENK_HEX[sonuc.kolon_karari])),
                                     ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    hikaye.append(karar_tablo)
    hikaye.append(Spacer(1, 4))
    hikaye.append(Paragraph(
        "Bu rapor bir ön kontrol aracının çıktısıdır; resmî denetim veya yapı denetim onayı yerine geçmez. "
        "Şüpheli ve uygun değil işaretli filizler metreyle doğrulanmalı ve sorumlu mühendise bildirilmelidir. "
        "Kolonun sonucu en kötü filizin sonucudur.", st["kucuk"]))

    if sonuc.uyarilar:
        hikaye.append(Paragraph("Uyarılar", st["h2"]))
        for u in sonuc.uyarilar:
            hikaye.append(Paragraph("• " + u, st["p"]))

    hikaye.append(Paragraph("Kolon ve proje bilgileri", st["h2"]))
    bilgi = [
        ["Üst kenar (metre)", f"{_sayi(k.en_mm)} × {_sayi(k.boy_mm)} mm", "Filiz", f"{k.filiz_adedi} adet Ø{k.filiz_capi_mm}"],
        ["Etriye / paspayı", f"Ø{k.etriye_capi_mm} / {_sayi(k.paspayi_mm)} mm", "Eleman konumu", "Dış eleman" if k.eleman_konumu == "dis" else "İç eleman"],
        ["Beton / çelik", f"{k.beton_sinifi.value} / {k.celik_sinifi.value}", "Hn / döşeme mesafesi", f"{_sayi(k.hn_mm)} / {_sayi(k.doseme_mesafesi_mm)} mm"],
    ]
    hikaye.append(tablo(bilgi, [38 * mm, 52 * mm, 38 * mm, 52 * mm], baslik_satiri=False))
    hikaye.append(Spacer(1, 4))
    hikaye.append(Paragraph("<b>Gerekli filiz boyu hesabı:</b> " + " · ".join(sonuc.gerekli_boy["aciklama"]), st["p"]))

    # Görseller. Filiz ölçümlerindeki fotoğraf sırası, yalnızca ölçüme katılan fotoğrafları sayar.
    katilan = [j for j, ff in enumerate(sonuc.fotolar) if ff.olcume_katildi]
    for i, (f, img) in enumerate(zip(sonuc.fotolar, goruntuler)):
        if img is None:
            continue
        vis = isaretli_gorsel(img, f, sonuc, katilan.index(i) if i in katilan else None)
        ok, kod = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        h, w = vis.shape[:2]
        gen = 85 * mm if w < h else 170 * mm
        yuk = gen * h / w
        if yuk > 120 * mm:
            yuk = 120 * mm
            gen = yuk * w / h
        hikaye.append(KeepTogether([
            Paragraph(f"Fotoğraf {i + 1}: {f.ad}" + ("" if f.olcume_katildi else " (ölçüme katılmadı)"), st["h2"]),
            Image(io.BytesIO(kod.tobytes()), width=gen, height=yuk),
        ]))

    # Filiz tablosu
    hikaye.append(Paragraph("Filiz bazında sonuçlar", st["h2"]))
    gerekli = sonuc.gerekli_boy["gerekli_boy_mm"]
    satirlar = [["No", "Boy (mm)", "Gerekli (mm)", "Kenar A / B (mm)", "Net paspayı (mm)", "Eğiklik", "Boy", "Paspayı", "Eğiklik", "Sonuç"]]
    renkler = []
    for r, (f, kr) in enumerate(zip(sonuc.filizler, sonuc.kararlar), start=1):
        eg = "—" if kr.egiklik is None else f"{kr.egiklik * 100:.1f}%"
        satirlar.append([
            str(f.no), f"{_sayi(kr.boy_mm)} ± {_sayi(kr.boy_hata_payi_mm)}", _sayi(gerekli),
            f"{_sayi(kr.kenar_a_mm)} / {_sayi(kr.kenar_b_mm)} ± {_sayi(kr.kenar_hata_payi_mm)}",
            _sayi(kr.net_paspayi_mm), eg, kr.boy_karari.etiket, kr.paspayi_karari.etiket,
            kr.egiklik_karari.etiket, kr.karar.etiket,
        ])
        for c, kk in ((6, kr.boy_karari), (7, kr.paspayi_karari), (8, kr.egiklik_karari), (9, kr.karar)):
            renkler.append((r, c, {Karar.UYGUN: "#DFF2E1", Karar.SUPHELI: "#FFF1C9", Karar.UYGUN_DEGIL: "#FAD4D4",
                                   Karar.OLCULEMEDI: "#EEEEEE"}[kk]))
    if len(satirlar) == 1:
        satirlar.append(["—"] * 10)
    hikaye.append(tablo(satirlar, [9 * mm, 24 * mm, 17 * mm, 28 * mm, 17 * mm, 14 * mm, 17 * mm, 17 * mm, 19 * mm, 19 * mm], renkler=renkler))
    hikaye.append(Spacer(1, 3))
    hikaye.append(Paragraph(
        "Kenar A: en doğrultusunda (K1–K4 veya K2–K3 kenarına), Kenar B: boy doğrultusunda (K1–K2 veya K3–K4 kenarına) "
        "filiz eksenine olan uzaklık. Net paspayı = en yakın kenar − Ø/2 − etriye çapı. Hata payı = max(2σ Monte Carlo, hedef pay). "
        "Filizler K1 köşesinden başlayarak K1 → K2 → K3 → K4 yönünde numaralandırılır.", st["kucuk"]))
    notlar = [f"Filiz {kr.no}: {n}" for kr in sonuc.kararlar for n in kr.notlar]
    if notlar:
        hikaye.append(Spacer(1, 3))
        for n in sorted(set(notlar), key=notlar.index)[:30]:
            hikaye.append(Paragraph("• " + n, st["kucuk"]))

    hikaye.append(Paragraph("Kolon kontrolleri", st["h2"]))
    kk = [["Kontrol", "Ölçülen / girilen", "Sınır", "Sonuç", "Kaynak"]]
    renk2 = []
    for r, c in enumerate(sonuc.kolon_kontrolleri, start=1):
        kk.append([c.ad, c.olculen, c.sinir, c.karar.etiket, c.kaynak + (f" ({c.not_})" if c.not_ else "")])
        renk2.append((r, 3, {Karar.UYGUN: "#DFF2E1", Karar.SUPHELI: "#FFF1C9", Karar.UYGUN_DEGIL: "#FAD4D4", Karar.OLCULEMEDI: "#EEEEEE"}[c.karar]))
    hikaye.append(tablo(kk, [32 * mm, 30 * mm, 35 * mm, 20 * mm, 63 * mm], renkler=renk2))

    hikaye.append(PageBreak())
    hikaye.append(Paragraph("Çekim ve görüntü kontrolü", st["h2"]))
    for f in sonuc.fotolar:
        sat = [["Kontrol", "Ölçülen", "Uygun aralık", "Sonuç"]]
        renk3 = []
        for r, c in enumerate(f.kalite.kontroller, start=1):
            sonuc_metni = "Uygun" if c.uygun else ("Uyarı" if not c.engelleyici else "Uygun değil")
            sat.append([c.ad, c.olculen, c.uygun_aralik, sonuc_metni])
            renk3.append((r, 3, "#DFF2E1" if c.uygun else ("#FFF1C9" if not c.engelleyici else "#FAD4D4")))
        icerik = [Paragraph(f"{f.ad}" + (f" — {f.hata}" if f.hata else ""), st["p"]),
                  tablo(sat, [55 * mm, 35 * mm, 50 * mm, 40 * mm], renkler=renk3)]
        for m in f.kalite.mesajlar:
            icerik.append(Paragraph("→ " + m, st["kucuk"]))
        icerik.append(Spacer(1, 5))
        hikaye.append(KeepTogether(icerik))

    hikaye.append(Paragraph("Kullanılan kurallar ve kaynakları", st["h2"]))
    kr = sonuc.ayarlar.kurallar
    kural_satir = [["Kural", "Değer", "Kaynak", "Madde doğrulandı"]]
    for ad, etiket in (("kenetlenme_katsayisi", "Kenetlenme katsayısı"), ("en_kucuk_bindirme", "En küçük bindirme"),
                       ("paspayi_dis_eleman", "Paspayı (dış eleman)"), ("paspayi_ic_eleman", "Paspayı (iç eleman)"),
                       ("egiklik_siniri", "Eğiklik sınırı"), ("hata_payi_boy", "Hedef hata payı (boy)"),
                       ("hata_payi_kenar", "Hedef hata payı (kenar)")):
        kural = getattr(kr, ad)
        kural_satir.append([etiket, f"{kural.deger:g} {kural.birim}", kural.kaynak, "Evet" if kural.madde_dogrulandi else "Hayır"])
    kural_satir.append(["En düşük beton sınıfı", kr.en_dusuk_beton_sinifi.value, "TBDY 2018, md. 7.2.5.1", "—"])
    hikaye.append(tablo(kural_satir, [45 * mm, 25 * mm, 85 * mm, 25 * mm]))
    hikaye.append(Spacer(1, 4))
    kal = sonuc.kalibrasyon
    hikaye.append(Paragraph(
        f"<b>Kalibrasyon:</b> {kal.get('aciklama', '')} Çözünürlük {kal.get('genislik')}×{kal.get('yukseklik')}"
        + (f", yeniden izdüşüm hatası {kal['rms_piksel']:.2f} piksel." if kal.get("rms_piksel") else "."), st["p"]))

    tampon = io.BytesIO()

    def sayfa(canvas, doc):
        """Her sayfanın altına kolon kodunu ve sayfa numarasını yazar."""
        canvas.saveState()
        canvas.setFont(normal, 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(15 * mm, 10 * mm, f"Kolon Filizi Kalite Kontrol Sistemi · {k.kolon_kodu}")
        canvas.drawRightString(195 * mm, 10 * mm, f"Sayfa {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(tampon, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                            bottomMargin=16 * mm, title=f"Kolon {k.kolon_kodu} filiz kontrol raporu",
                            author="Kolon Filizi Kalite Kontrol Sistemi")
    doc.build(hikaye, onFirstPage=sayfa, onLaterPages=sayfa)
    veri = tampon.getvalue()
    if yol is not None:
        Path(yol).parent.mkdir(parents=True, exist_ok=True)
        Path(yol).write_bytes(veri)
    return veri
