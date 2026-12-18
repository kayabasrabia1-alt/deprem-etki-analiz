from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import requests
from io import StringIO

# Her iki eğitilmiş modeli yükle (Sınıflandırma + Regresyon)
siniflandirma_modeli = joblib.load("deprem_etki_modeli.joblib")
regresyon_modeli = joblib.load("deprem_regresyon_modeli.joblib")

app = FastAPI(
    title="Deprem Büyüklüğü ve Etki Analizi Platformu",
    description="Sınıflandırma ve Regresyon modelleriyle deprem etki düzeyi ve sayısal şiddet skoru tahmini.",
    version="4.0.0"
)

class DepremVerisi(BaseModel):
    latitude: float = 40.91
    longitude: float = 34.26
    depth: float = 10.0
    mag: float = 5.4
    nst: float = 65.0
    gap: float = 68.0
    dmin: float = 0.9
    rms: float = 0.85

def bolge_belirle(lat: float, lon: float) -> str:
    if lat >= 39.8 and lon <= 31.5:
        return 'Marmara'
    elif lat < 39.8 and lon <= 30.5:
        return 'Ege'
    elif lat < 38.5 and 30.5 < lon <= 38.0:
        return 'Akdeniz_GA_Fay'
    elif lat >= 39.5 and lon > 31.5:
        return 'Kuzey_Anadolu_Fayi'
    else:
        return 'Ic_ve_Dogu_Anadolu'

def bolge_turkce_adi(kod: str) -> str:
    isimler = {
        'Marmara': 'Marmara Fay Kuşağı',
        'Ege': 'Ege Graben Sistemi',
        'Akdeniz_GA_Fay': 'Doğu Anadolu / Akdeniz Fayı',
        'Kuzey_Anadolu_Fayi': 'Kuzey Anadolu Fay Hattı (KAF)',
        'Ic_ve_Dogu_Anadolu': 'İç ve Doğu Anadolu Sismik Bölgesi'
    }
    return isimler.get(kod, kod)

@app.post("/predict")
def etki_tahmin_et(veri: DepremVerisi):
    bolge = bolge_belirle(veri.latitude, veri.longitude)
    girdi_df = pd.DataFrame([{
        'latitude': veri.latitude,
        'longitude': veri.longitude,
        'depth': veri.depth,
        'mag': veri.mag,
        'nst': veri.nst,
        'gap': veri.gap,
        'dmin': veri.dmin,
        'rms': veri.rms,
        'seismic_zone': bolge
    }])
    
    # 1. Sınıflandırma Tahmini (Etki Düzeyi)
    tahmin_sinif = str(siniflandirma_modeli.predict(girdi_df)[0])
    olasiliklar = siniflandirma_modeli.predict_proba(girdi_df)[0]
    siniflar = siniflandirma_modeli.classes_
    
    # 2. Regresyon Tahmini (Sayısal Etki Skoru)
    tahmin_skor = round(float(regresyon_modeli.predict(girdi_df)[0]), 2)
    
    return {
        "tespit_edilen_bolge": bolge,
        "bolge_adi": bolge_turkce_adi(bolge),
        "tahmin_edilen_etki_sinifi": tahmin_sinif,
        "tahmin_edilen_etki_skoru": tahmin_skor,
        "sinif_olasiliklari": {str(s): round(float(o), 4) for s, o in zip(siniflar, olasiliklar)}
    }

@app.get("/son-depremler")
def son_depremler():
    url = (
        "https://earthquake.usgs.gov/fdsnws/event/1/query?"
        "format=csv&limit=12&minmagnitude=3.5"
        "&minlatitude=35.0&maxlatitude=43.0&minlongitude=25.0&maxlongitude=46.0"
    )
    try:
        resp = requests.get(url, timeout=8)
        df_son = pd.read_csv(StringIO(resp.text))
        kayitlar = []
        for _, row in df_son.iterrows():
            lat = float(row['latitude'])
            lon = float(row['longitude'])
            bolge = bolge_belirle(lat, lon)
            girdi = pd.DataFrame([{
                'latitude': lat,
                'longitude': lon,
                'depth': max(float(row['depth']), 1.0),
                'mag': float(row['mag']),
                'nst': float(row['nst']) if pd.notnull(row['nst']) else 65.0,
                'gap': float(row['gap']) if pd.notnull(row['gap']) else 68.0,
                'dmin': float(row['dmin']) if pd.notnull(row['dmin']) else 0.9,
                'rms': float(row['rms']) if pd.notnull(row['rms']) else 0.85,
                'seismic_zone': bolge
            }])
            etki_sinif = str(siniflandirma_modeli.predict(girdi)[0])
            etki_skor = round(float(regresyon_modeli.predict(girdi)[0]), 2)
            kayitlar.append({
                "zaman": str(row['time'])[:16].replace("T", " "),
                "yer": str(row['place']),
                "buyukluk": round(float(row['mag']), 1),
                "derinlik": round(float(row['depth']), 1),
                "etki": etki_sinif,
                "skor": etki_skor
            })
        return {"durum": "basarili", "depremler": kayitlar}
    except Exception as e:
        return {"durum": "hata", "mesaj": str(e), "depremler": []}

@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    return """
    <!DOCTYPE html>
    <html lang="tr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Türkiye Deprem Bilgi ve Etki Analizi Sistemi</title>
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f1f5f9; color: #1e293b; margin: 0; padding: 0; }
            header { background: #0f172a; color: white; padding: 20px 36px; display: flex; justify-content: space-between; align-items: center; }
            header h1 { margin: 0; font-size: 21px; }
            .api-link { color: #38bdf8; text-decoration: none; font-size: 13px; background: #1e293b; padding: 8px 14px; border-radius: 8px; }
            .container { max-width: 1240px; margin: 28px auto; padding: 0 20px; display: grid; grid-template-columns: 1.25fr 1fr; gap: 24px; }
            .card { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }
            .card h2 { margin-top: 0; font-size: 17.5px; border-bottom: 2px solid #f1f5f9; padding-bottom: 12px; color: #0f172a; }
            table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13.5px; }
            th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #e2e8f0; }
            th { color: #64748b; font-weight: 600; }
            .badge { padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 12px; display: inline-block; }
            .Dusuk { background: #dcfce7; color: #166534; }
            .Orta { background: #fef3c7; color: #92400e; }
            .Yuksek { background: #fee2e2; color: #991b1b; }
            .form-group { margin-bottom: 16px; }
            label { display: block; font-weight: 600; margin-bottom: 6px; font-size: 14px; }
            select, input[type="range"] { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 14px; box-sizing: border-box; }
            .val-display { float: right; color: #2563eb; font-weight: bold; }
            button { width: 100%; background: #2563eb; color: white; border: none; padding: 14px; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; margin-top: 6px; }
            button:hover { background: #1d4ed8; }
            .sonuc-kutusu { margin-top: 20px; padding: 18px; border-radius: 10px; background: #f8fafc; border: 1px solid #cbd5e1; display: none; }
            .metrik-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
            .metrik-kutu { background: white; padding: 12px; border-radius: 8px; border: 1px solid #e2e8f0; text-align: center; }
            .metrik-etiket { font-size: 11.5px; color: #64748b; margin-bottom: 4px; }
            .metrik-deger { font-size: 18px; font-weight: bold; color: #0f172a; }
            .oneri-listesi { margin: 10px 0 0 0; padding-left: 18px; font-size: 13px; color: #334155; line-height: 1.6; }
            @media (max-width: 900px) { .container { grid-template-columns: 1fr; } }
        </style>
    </head>
    <body>
        <header>
            <div>
                <h1>Türkiye Deprem Bilgi ve Etki Analizi</h1>
                <small style="color:#94a3b8;">Sınıflandırma ve Regresyon Modelleri ile Sismik Etki Değerlendirme Sistemi</small>
            </div>
            <div>
                <a href="/docs" class="api-link" target="_blank">Teknik API (/docs) ↗</a>
            </div>
        </header>

        <div class="container">
            <!-- SOL KOLON: SON DEPREMLER -->
            <div class="card">
                <h2>Son Gerçekleşen Depremler (Canlı Veri ve Model Tahminleri)</h2>
                <p style="font-size:13px; color:#64748b; margin-top:0;">USGS sismik ağından alınan son depremler için modellerimizin hesapladığı etki sınıfı ve sayısal şiddet skoru:</p>
                <div id="deprem-tablo-alani">Veriler yükleniyor...</div>
            </div>

            <!-- SAĞ KOLON: OLASI DEPREM SİMÜLATÖRÜ -->
            <div class="card">
                <h2>Olası Deprem Etki ve Şiddet Simülatörü</h2>
                <p style="font-size:13px; color:#64748b; margin-top:0;">Bölge, deprem büyüklüğü ve derinliği seçerek olası etki düzeyini ve sayısal etki skorunu hesaplayın:</p>
                
                <div class="form-group">
                    <label>Bölge / Fay Hattı Seçimi</label>
                    <select id="sehir">
                        <option value="40.98,28.97">İstanbul / Marmara Bölgesi</option>
                        <option value="38.42,27.14">İzmir / Ege Bölgesi</option>
                        <option value="37.58,36.93">Kahramanmaraş / Doğu Anadolu Fayı</option>
                        <option value="39.75,39.50">Erzincan / Kuzey Anadolu Fayı</option>
                        <option value="38.50,43.38">Van / Doğu Anadolu Bölgesi</option>
                    </select>
                </div>

                <div class="form-group">
                    <label>Deprem Büyüklüğü (Mw): <span class="val-display" id="mag-val">5.4</span></label>
                    <input type="range" id="mag" min="4.0" max="7.8" step="0.1" value="5.4" oninput="document.getElementById('mag-val').innerText = this.value">
                </div>

                <div class="form-group">
                    <label>Odak Derinliği (km): <span class="val-display" id="depth-val">10 km</span></label>
                    <input type="range" id="depth" min="2" max="23" step="1" value="10" oninput="document.getElementById('depth-val').innerText = this.value + ' km'">
                    <small style="color:#64748b; font-size:12px;">* Yüzeye yakın (sığ) depremler daha yüksek etki skoru üretir.</small>
                </div>

                <button onclick="etkiHesapla()">Olası Etki Sınıfını ve Skorunu Hesapla</button>

                <div class="sonuc-kutusu" id="sonuc-kutusu">
                    <div class="metrik-grid">
                        <div class="metrik-kutu">
                            <div class="metrik-etiket">Sınıflandırma Tahmini</div>
                            <div id="sonuc-sinif-badge"></div>
                        </div>
                        <div class="metrik-kutu">
                            <div class="metrik-etiket">Regresyon Etki Skoru</div>
                            <div class="metrik-deger" id="sonuc-skor-deger">-</div>
                        </div>
                    </div>
                    <div id="sonuc-bolge" style="font-size:12.5px; color:#475569; margin-bottom:8px;"></div>
                    <p id="sonuc-aciklama" style="font-size:13.5px; margin:0; line-height:1.5;"></p>
                    <hr style="border:none; border-top:1px solid #e2e8f0; margin:12px 0;">
                    <strong style="font-size:13px; color:#0f172a;">Vatandaş İçin Önerilen Aksiyonlar:</strong>
                    <ul class="oneri-listesi" id="oneri-listesi"></ul>
                </div>
            </div>
        </div>

        <script>
            async function sonDepremleriGetir() {
                const alan = document.getElementById("deprem-tablo-alani");
                try {
                    const res = await fetch("/son-depremler");
                    const data = await res.json();
                    if (data.depremler && data.depremler.length > 0) {
                        let html = `<table><tr><th>Tarih (UTC)</th><th>Konum</th><th>Büyüklük</th><th>Derinlik</th><th>Etki Skoru</th><th>Etki Sınıfı</th></tr>`;
                        data.depremler.slice(0, 10).forEach(d => {
                            let etiket = d.etki === "Yuksek" ? "Yüksek" : (d.etki === "Orta" ? "Orta" : "Düşük");
                            html += `<tr>
                                <td>${d.zaman}</td>
                                <td>${d.yer}</td>
                                <td><strong>${d.buyukluk}</strong></td>
                                <td>${d.derinlik} km</td>
                                <td><strong>${d.skor}</strong></td>
                                <td><span class="badge ${d.etki}">${etiket}</span></td>
                            </tr>`;
                        });
                        html += `</table>`;
                        alan.innerHTML = html;
                    } else {
                        alan.innerHTML = "Canlı veri şu an alınamadı.";
                    }
                } catch (e) {
                    alan.innerHTML = "Bağlantı hatası oluştu.";
                }
            }

            async function etkiHesapla() {
                const coords = document.getElementById("sehir").value.split(",");
                const payload = {
                    latitude: parseFloat(coords[0]),
                    longitude: parseFloat(coords[1]),
                    mag: parseFloat(document.getElementById("mag").value),
                    depth: parseFloat(document.getElementById("depth").value)
                };

                const res = await fetch("/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                
                const kutu = document.getElementById("sonuc-kutusu");
                const sinifBadge = document.getElementById("sonuc-sinif-badge");
                const skorDeger = document.getElementById("sonuc-skor-deger");
                const bolgeEl = document.getElementById("sonuc-bolge");
                const aciklama = document.getElementById("sonuc-aciklama");
                const oneriListesi = document.getElementById("oneri-listesi");

                kutu.style.display = "block";
                skorDeger.innerText = data.tahmin_edilen_etki_skoru;
                bolgeEl.innerText = `Tespit Edilen Fay Bölgesi: ${data.bolge_adi}`;
                oneriListesi.innerHTML = "";

                let oneriler = [];
                if (data.tahmin_edilen_etki_sinifi === "Yuksek") {
                    sinifBadge.innerHTML = `<span class="badge Yuksek" style="font-size:14px;">YÜKSEK ETKİ</span>`;
                    aciklama.innerText = "Sığ odak derinliği ve yüksek enerji salınımı nedeniyle yüzeyde şiddetli sarsıntı ve yapısal hasar riski bulunmaktadır.";
                    oneriler = [
                        "e-Devlet üzerinden mahallenizdeki AFAD Acil Toplanma Alanını önceden kontrol edin.",
                        "Bina içi ağır dolap ve beyaz eşyaları mutlaka duvara sabitleyin.",
                        "Sarsıntı anında ÇÖK-KAPAN-TUTUN pozisyonu alın, asansör ve merdivenlerden uzak durun."
                    ];
                } else if (data.tahmin_edilen_etki_sinifi === "Orta") {
                    sinifBadge.innerHTML = `<span class="badge Orta" style="font-size:14px;">ORTA ETKİ</span>`;
                    aciklama.innerText = "Yerleşim merkezlerinde belirgin şekilde hissedilir; eşya devrilmeleri ve eski yapılarda yüzeysel çatlaklar oluşabilir.";
                    oneriler = [
                        "Deprem çantanızın (su, el feneri, powerbank, ilk yardım) erişilebilir noktada olduğundan emin olun.",
                        "Sarsıntı sonrası doğalgaz ve elektrik vanalarını kontrol edin."
                    ];
                } else {
                    sinifBadge.innerHTML = `<span class="badge Dusuk" style="font-size:14px;">DÜŞÜK ETKİ</span>`;
                    aciklama.innerText = "Yüzeyde yıkıcı etki beklenmez; merkez üssüne yakın bölgelerde hafif sarsıntı olarak hissedilir.";
                    oneriler = [
                        "Panik yapmadan resmi kurumların (AFAD / Kandilli) bilgilendirmelerini takip edin.",
                        "Olası artçı sarsıntılara karşı devrilebilecek eşyalardan uzak durun."
                    ];
                }

                oneriler.forEach(item => {
                    const li = document.createElement("li");
                    li.innerText = item;
                    oneriListesi.appendChild(li);
                });
            }

            sonDepremleriGetir();
        </script>
    </body>
    </html>
    """