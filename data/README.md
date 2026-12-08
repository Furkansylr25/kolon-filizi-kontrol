# data/

Saha fotoğrafları, metre ölçümleri ve uygulamanın kayıtları bu klasöre konur. İçerik Git'e eklenmez (`.gitignore`); yalnızca bu açıklama dosyası depoda durur.

```
data/
  kalibrasyon/            dama tahtası fotoğrafları (telefon başına bir klasör)
  kalibrasyon.json        python -m filiz kalibre data\kalibrasyon  çıktısı
  saha/
    S12/
      S12_foto1.jpg
      S12_foto2.jpg
      is.json             python -m filiz olc  için iş dosyası (köşe/filiz noktaları)
  metre_olcumleri.csv     her filiz için bir satır (biçim: README.md, "Metre ölçüm CSV formatı")
  uygulama/               web uygulamasının veritabanı, yüklenen fotoğraflar ve PDF raporlar
  sentetik/               python -m filiz sentetik-uret  ile üretilen test verisi
```

Fotoğraflar telefondan orijinal hâliyle aktarılır; WhatsApp gibi sıkıştıran uygulamalar kullanılmaz.
