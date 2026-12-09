"""`olc` komutu ve uçtan uca akış (3. hafta: elle işaretlenen noktalarla ölçüm)."""

import pytest

from filiz import sentetik as s
from filiz.boru_hatti import FotoGirdisi, kolonu_degerlendir
from filiz.config import ayarlari_sozlukten_oku
from filiz.measurement import FilizGozlemi


@pytest.fixture(scope="module")
def sahne():
    kam = s.telefon_kamerasi(3000, 4000)
    yer = s.filiz_yerlesimi(300, 300, 4, 16, paspayi=32)
    boylar = [1620, 1300, 1600, 1610]   # 2. filiz kısa kesilmiş (kusur)
    kol = s.SentetikKolon("D1", 300, 300, [s.SentetikFiliz(x, y, b) for (x, y), b in zip(yer, boylar)])
    fotolar = [s.kolon_fotografi(kol, kam, 2.2, 1.0, a, tohum=i) for i, a in enumerate((-125, -55))]
    return kam, kol, fotolar


@pytest.fixture
def ayarlar(ornek_sozluk):
    ornek_sozluk["kolon"].update({"kolon_kodu": "D1", "en_mm": 300, "boy_mm": 300, "filiz_adedi": 4})
    return ayarlari_sozlukten_oku(ornek_sozluk)


def test_elle_isaretli_noktalarla_kolon_olculur(sahne, ayarlar):
    kam, kol, fotolar = sahne
    f = fotolar[0]
    gor = [FilizGozlemi(tuple(a), tuple(b)) for (a, b), v in zip(f.filiz_px, f.gorunur) if v]
    sonuc = kolonu_degerlendir(ayarlar, kam, [FotoGirdisi("D1_foto1", f.goruntu, f.koseler_px, gor)])
    assert len(sonuc.filizler) == len(gor)
    assert min(x.boy_mm for x in sonuc.filizler) == pytest.approx(1300, abs=10)
    assert sonuc.sozluk()["kolon_kodu"] == "D1"


def test_olc_komutu_is_dosyasiyla_olcer(sahne, ornek_sozluk, tmp_path, capsys):
    """3. hafta: elle işaretlenen noktalar JSON iş dosyasından okunup kolon ölçülür."""
    import json

    import yaml

    from filiz.__main__ import main
    from filiz.goruntu import goruntu_yaz

    kam, kol, fotolar = sahne
    f = fotolar[0]
    ornek_sozluk["kolon"].update({"kolon_kodu": "D1", "en_mm": 300, "boy_mm": 300, "filiz_adedi": 4})
    (tmp_path / "ayar.yaml").write_text(yaml.safe_dump(ornek_sozluk, allow_unicode=True), encoding="utf-8")
    kam.kaydet(tmp_path / "kalibrasyon.json")
    goruntu_yaz(tmp_path / "D1_foto1.jpg", f.goruntu)
    filizler = [{"taban_px": a.tolist(), "uc_px": b.tolist()} for (a, b), v in zip(f.filiz_px, f.gorunur) if v]
    is_dosyasi = {
        "ayarlar": "ayar.yaml", "kalibrasyon": "kalibrasyon.json", "cikti": str(tmp_path / "cikti"),
        "fotograflar": [{"dosya": "D1_foto1.jpg", "koseler_px": f.koseler_px.tolist(), "filizler": filizler}],
    }
    (tmp_path / "is.json").write_text(json.dumps(is_dosyasi), encoding="utf-8")

    assert main(["olc", str(tmp_path / "is.json")]) == 0
    sonuc = json.loads((tmp_path / "cikti" / "sonuc.json").read_text(encoding="utf-8"))
    assert len(sonuc["filizler"]) == len(filizler)
    assert min(x["boy_mm"] for x in sonuc["filizler"]) == pytest.approx(1300, abs=10)
    assert "D1" in capsys.readouterr().out
