# String Art Algorithm

Bir portre fotoğrafını, dairesel bir tahtadaki çivilere **tek parça iplikle** sarılarak yapılabilecek bir string art'a dönüştürür.

![Hedef ve sonuç](docs/example_compare.jpg)

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python stringart.py -i input/face.jfif -o output/v4/face
```

Örnek fotoğraf yaklaşık 15–20 saniyede işlenir. Çıktılar:

| Dosya | Ne işe yarar |
|---|---|
| `face.png` | Tahtanın gerçek boyutlu simülasyonu (4000 px) |
| `face_compare.png` | Hedef görüntü ve sonuç yan yana |
| `face_order.txt` | Çivi sırası, iplikle uygulamak için |
| `face_nails.svg` | 1:1 ölçekli çivi şablonu: yazdır, tahtaya yapıştır, işaretli yerlere çak |
| `face_stats.json` | Kullanılan ayarlar, iplik sayısı ve toplam iplik uzunluğu |

## Önemli ayarlar

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--nails` | 300 | Çivi sayısı. Ne kadar çok olursa detay o kadar artar. |
| `--diameter` | 600 | Tahta (çivi çemberi) çapı, mm |
| `--thread` | 0.12 | İplik kalınlığı, mm. **Kendi ipliğini ölç ve buraya gir.** Simülasyon bu değere göre hesaplanır. |
| `--zoom` | 1.6 | Kırpma boyutu / yüz genişliği. Değer küçüldükçe yüz daireyi daha çok doldurur. |
| `--gamma` | 0.8 | 1'den küçük değerler ara tonları koyulaştırır. |
| `--over-dark` | 0.5 | Fotoğraftan koyu çıkmanın cezası. Düşük değer detayı öne çıkarır, yüksek değer cildi daha temiz bırakır. |
| `--bg-fade` | 0.85 | Arka planı beyaza yaklaştırır. Kişi, GrabCut ile otomatik olarak ayrılır. |
| `--max-lines` | 6000 | Üst sınır. Algoritma, iplik eklemek görüntüyü iyileştirmediği noktada kendiliğinden durur. |
| `--face x,y,w,h` | otomatik | Yüz otomatik bulunamazsa yüz kutusunu elle ver. |
| `--crop cx,cy,size` | otomatik | Kırpmayı tamamen elle ayarla. |

**İpucu:** En büyük kalite artışı daha iyi bir fotoğraftan gelir: en az 800 px, önden, iyi ışıklı ve sade arka planlı olmalı. `input/face.jfif` yalnızca 183×275 px, bu yüzden burun gibi düşük kontrastlı detaylar kayboluyor.

## Nasıl çalışıyor?

1. **Ön işleme:** Yüz bulunur (OpenCV Haar, yoksa MediaPipe), kare kırpılır, CLAHE ile lokal kontrast artırılır ve seviyeler ayarlanır. Kişi GrabCut ile arka plandan ayrılır.
2. **Önem haritası:** Yüz bölgesi ve kenarlar (göz, kaş, ağız) daha yüksek ağırlık alır. Göz ya da ağız için sabit koordinat kullanılmaz; ağırlıklar her fotoğraftan yeniden hesaplanır.
3. **Fiziksel iplik modeli:** Her ipliğin piksele kattığı koyuluk, gerçek iplik kalınlığı ile piksel boyutunun oranıdır. Üst üste binen iplikler doyar: `d' = 1 - (1-d)(1-c)`. Siyahtan daha koyu bir değer oluşmaz.
4. **Greedy yol:** Bulunulan çividen çıkabilecek tüm ipliklerin hata azaltımı tek bir vektörel işlemde hesaplanır ve en iyisi seçilir. Yol baştan sona kesintisizdir.
5. **Render:** Seçilen yol, gerçek iplik kalınlığıyla yüksek çözünürlükte çizilir. Simülasyon ile optimizasyonun modeli aynıdır, yani PNG'de gördüğün sonuç tahtada elde edeceğin sonuçtur.

## Eski sürümlerden (v1–v3) farkı

![Eski v3 ve yeni v4](docs/legacy_vs_v4.jpg)

*Solda eski v3 "ultimate", sağda v4.*

Eski kodlar `legacy/` klasöründe duruyor. Bu sürümlerde şu sorunlar vardı:

- **Çivi sırası eksikti.** Yol, her piramit seviyesinde ve aşamada `[0]`'a sıfırlanıyordu. Örneğin `out_8k_order.txt` sadece 8 çivi içeriyordu; 350 bin adımın neredeyse tamamı kayboluyordu.
- **PNG gerçekte yapılabilecek sonucu göstermiyordu.** Her çizgi değişken "alfa" koyulukla çiziliyordu, ama gerçek ipliğin koyuluğu sabittir.
- **Göz ve ağız bölgeleri sabit koordinatlardaydı.** Bu yüzden başka bir fotoğrafta bozuluyorlardı (alttaki yatay bant da buradan geliyordu).
- **Çok yavaştı.** Saatler sürüyordu; yeni sürüm saniyeler içinde bitiyor.
