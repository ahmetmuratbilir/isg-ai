import requests
import json

def get_ai_insight(risk, angles, owas, job_type="Genel İSG"):
    """
    İşçinin anlık postür verisini yerel Ollama (Llama 3) modeline gönderip 
    ISG uzmanı perspektifinden tavsiyeler içeren JSON döner.
    """
    prompt = f"""
    Sen bir İş Sağlığı ve Güvenliği (İSG) uzmanı yapay zekasın. Analiz edilen işin tipi: '{job_type}'.
    Bir işçinin anlık ergonomi verileri eline ulaştı:
    - Genel Risk Seviyesi: {risk}
    - Bel Eğimi: {angles['bel_egimi']}°
    - Omuz Açıları: Sol {angles['omuz_acisi_sol']}°, Sağ {angles['omuz_acisi_sag']}°
    - Diz Açıları: Sol {angles['diz_acisi_sol']}°, Sağ {angles['diz_acisi_sag']}°
    - OWAS Girdileri -> Sırt: {owas['sirt']}, Kol: {owas['kollar']}, Bacak: {owas['bacaklar']}
    
    Görevin bu duruşu '{job_type}' bağlamında analiz etmek ve SADECE AŞAĞIDAKİ JSON FORMATINDA çıktı vermektir. Başka hiçbir açıklama metni yazma:
    {{
      "risk_seviyesi": "{risk}",
      "sorunlu_eklem": "en çok zorlanan eklem (ör: Bel, Omuz)",
      "sorun_aciklamasi": "1 cümlede biyomekanik tehlikenin nedeni (İş tipine özgü değerlendir)",
      "cozum": {{
        "muhendislik": "yapısal veya ekipman destekli çözüm (ör: vinç, kaldırma masası)",
        "yonetimsel": "iş rotasyonu veya dinlenme molası tavsiyesi",
        "kisisel": "işçinin postürünü nasıl düzeltmesi gerektiği"
      }}
    }}
    """
    
    try:
        # Yerel Ollama API'sine istek atıyoruz (İnternet gerektirmez, veri dışarı çıkmaz)
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",  # Sisteminde kurulu olan modele göre (llama3, mistral vb.) değiştirilebilir
                "prompt": prompt,
                "stream": False,
                "format": "json"    # Ollama'nın kesin JSON dönmesini zorlar
            },
            timeout=10 # LLM yanıtı biraz sürebilir
        )
        
        if response.status_code == 200:
            return json.loads(response.json()["response"])
        else:
            print(f"[LLM HATA] HTTP Kodu: {response.status_code}")
            
    except requests.exceptions.RequestException as e:
        print(f"[LLM BAĞLANTI HATASI] Ollama çalışmıyor olabilir: {e}")
        
    return None

# Test bloğu
if __name__ == "__main__":
    print("Ollama Testi Başlatılıyor...")
    ornek_acilar = {"bel_egimi": 45.2, "omuz_acisi_sol": 110.5, "omuz_acisi_sag": 105.0, "diz_acisi_sol": 160, "diz_acisi_sag": 160}
    ornek_owas = {"sirt": 3, "kollar": 3, "bacaklar": 2, "yuk_kg": 0}
    
    sonuc = get_ai_insight("Tehlikeli 🔴", ornek_acilar, ornek_owas)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
