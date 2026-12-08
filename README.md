# Kolon Filizi Kalite Kontrol Sistemi

Beton döküldükten sonra kolon filizlerini telefon fotoğrafıyla ölçen ve projeye uygunluğunu raporlayan web uygulaması. Yapay zekâ kullanmaz; klasik görüntü işleme, kamera kalibrasyonu ve projektif geometriyle çalışır.

Atatürk Üniversitesi · Bilgisayar Mühendisliği · Bitirme Projesi
Ekip: Furkan Söyler, Muhammed İlker Ağdaş, Efdal Kalyenci

## Durum: 1. hafta — proje altyapısı

Parametre dosyası şeması (`config`), metre ölçüm CSV formatı (`data_format`), kurulum betiği ve
sürekli entegrasyon (GitHub Actions) hazır. Görüntü işleme modülleri sonraki haftalarda eklenecek.

## Kurulum (Windows 10/11 x64)

Gereken tek şey 64-bit **Python 3.12 veya üstü** (python.org). Yönetici yetkisi ve Docker gerekmez.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\kurulum.ps1
```

Betik `.venv` sanal ortamını kurar, sabit sürümlü bağımlılıkları yükler, testleri ve `pip-audit` taramasını çalıştırır.

## Kullanım

```powershell
.venv\Scripts\python -m filiz config-dogrula config\ornek_proje.yaml   # parametre dosyasını doğrular
.venv\Scripts\python -m filiz csv-sablon data\metre_olcumleri.csv      # boş metre ölçüm şablonu
.venv\Scripts\python -m filiz csv-dogrula data\metre_olcumleri.csv     # doldurulan CSV'yi doğrular
.venv\Scripts\python -m pytest                                         # testler
```

## Proje yapısı

```
src/filiz/          ölçüm çekirdeği (arayüzden bağımsız kütüphane)
  config.py         parametre şemaları ve YAML okuma
  data_format.py    metre ölçüm CSV formatı, kolon bazlı ayarlama/test ayrımı
  __main__.py       komut satırı
config/             parametre dosyaları (YAML)
data/               fotoğraflar, metre ölçümleri (Git'e eklenmez)
tests/              birim testleri
scripts/            Windows kurulum betiği
```

## Parametre dosyası

`config/ornek_proje.yaml` üç bölümden oluşur:

| Bölüm | İçerik |
|---|---|
| `kolon` | Metreyle ölçülen gerçek üst kenar ölçüleri, statik projeden filiz çapı/adedi, etriye, paspayı, beton/çelik sınıfı, Hn, döşeme mesafesi |
| `kurallar` | Yönetmelik sınırları; her kural değer, birim, kaynak ve "madde doğrulandı mı" bilgisiyle tutulur |
| `cekim` | Çekim geometrisi eşikleri (2. haftadaki deneme çekimleriyle netleşecek) |

## Metre ölçüm CSV formatı

Her filiz için bir satır. Excel'de "CSV UTF-8" olarak kaydedilir; ayraç `;` veya `,`, ondalık `,` veya `.` olabilir.

| Sütun | Zorunlu | Açıklama |
|---|---|---|
| `kolon` | ✔ | Kolon kodu (ör. S12) |
| `kolon_en_mm`, `kolon_boy_mm` | ✔ | Üst kenarın metreyle ölçülen gerçek ölçüsü |
| `fotograflar` | ✔ | Fotoğraf adları, dikey çizgiyle ayrılır (S12_foto1\|S12_foto2) |
| `filiz_no` | ✔ | K1 köşesinden başlayıp K1→K2→K3→K4 yönünde 1'den başlayan numara |
| `cap_mm` | ✔ | Statik projedeki filiz çapı |
| `boy_metre_mm` | ✔ | Metreyle ölçülen filiz boyu |
| `boy_metre_tekrar_mm` | | İkinci metre ölçümü (tekrar yapılmadıysa boş) |
| `kenar_a_mm`, `kenar_b_mm` | ✔ | En doğrultusunda / boy doğrultusunda en yakın kenara uzaklık (filiz eksenine) |
| `hava_isik` | | Bulutlu, güneşli vb. |
| `not` | | Serbest not |

Ayarlama/test ayrımı kolon bazında yapılır (≈%30 / %70) ve sabit tohumla her seferinde aynı çıkar (`filiz.data_format.kolon_bazli_ayir`). Hata payları ayarlama kolonlarından belirlenir; başarı ölçütleri test kolonlarında hesaplanır.
