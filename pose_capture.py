"""
ISG Dijital İkiz Sistemi — Adım 1: Algılama Katmanı
Görev: Video/webcam'dan MediaPipe ile 33 landmark çıkar, eklem açılarını hesapla.
Kullanım: python pose_capture.py --source 0         (webcam)
           python pose_capture.py --source video.mp4 (dosya)
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import time
import sys

# ── MediaPipe başlat ────────────────────────────────────────────────────────
mp_pose     = mp.solutions.pose
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

# Landmark isim → indeks haritası (kullanacaklarımız)
LM = mp_pose.PoseLandmark


# ── Yardımcı: 3 nokta arası açı hesapla ───────────────────────────────────
def calc_angle(a, b, c):
    """
    a, b, c: (x, y) tuple — b merkez nokta.
    Döndürür: 0-180 derece arası açı.
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


# ── Yardımcı: landmark → (x, y) piksel veya normalize koordinat ───────────
def lm_xy(landmarks, idx, w=1, h=1):
    """Belirli bir landmark'ın normalize (0-1) veya piksel koordinatını döndürür."""
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)


# ── Eklem açılarını hesapla ────────────────────────────────────────────────
def compute_joint_angles(landmarks):
    """
    MediaPipe landmark listesinden 6 kritik eklem açısı hesaplar.
    Döndürür: dict (derece cinsinden)
    """
    def xy(idx):
        return lm_xy(landmarks, idx)

    # Bel eğimi: sol kalça - sol omuz - baş çizgisine göre dikey açı
    # (sol kalça → sol omuz vektörünün dikeyden sapması)
    left_hip    = xy(LM.LEFT_HIP)
    left_shoulder = xy(LM.LEFT_SHOULDER)
    right_hip   = xy(LM.RIGHT_HIP)
    right_shoulder = xy(LM.RIGHT_SHOULDER)
    nose        = xy(LM.NOSE)
    left_elbow  = xy(LM.LEFT_ELBOW)
    right_elbow = xy(LM.RIGHT_ELBOW)
    left_wrist  = xy(LM.LEFT_WRIST)
    right_wrist = xy(LM.RIGHT_WRIST)
    left_knee   = xy(LM.LEFT_KNEE)
    right_knee  = xy(LM.RIGHT_KNEE)
    left_ankle  = xy(LM.LEFT_ANKLE)
    right_ankle = xy(LM.RIGHT_ANKLE)

    # Bel eğimi: kalça orta ile omuz orta arasındaki vektörün, dikey (Y) ekseni ile yaptığı açı.
    # Görüntü koordinatlarında Y aşağı doğru artar, bu yüzden "yukarı" (0, -1) yönüdür.
    hip_mid = ((left_hip[0]+right_hip[0])/2, (left_hip[1]+right_hip[1])/2)
    shoulder_mid = ((left_shoulder[0]+right_shoulder[0])/2,
                    (left_shoulder[1]+right_shoulder[1])/2)
    
    vertical_up_from_hip = (hip_mid[0], hip_mid[1] - 1.0)
    bel_egimi = calc_angle(shoulder_mid, hip_mid, vertical_up_from_hip)

    # Omuz açıları: dirsek - omuz - kalça
    omuz_sol  = calc_angle(left_elbow,  left_shoulder,  left_hip)
    omuz_sag  = calc_angle(right_elbow, right_shoulder, right_hip)

    # Dirsek açıları: omuz - dirsek - bilek
    dirsek_sol = calc_angle(left_shoulder, left_elbow, left_wrist)
    dirsek_sag = calc_angle(right_shoulder, right_elbow, right_wrist)

    # Diz açıları: kalça - diz - ayak bileği
    diz_sol   = calc_angle(left_hip,  left_knee,  left_ankle)
    diz_sag   = calc_angle(right_hip, right_knee, right_ankle)

    # Boyun eğimi: burun - omuz orta - kalça orta
    boyun_egimi = calc_angle(nose, shoulder_mid, hip_mid)

    return {
        "bel_egimi":      round(bel_egimi,  1),
        "omuz_acisi_sol": round(omuz_sol,   1),
        "omuz_acisi_sag": round(omuz_sag,   1),
        "dirsek_acisi_sol":round(dirsek_sol, 1),
        "dirsek_acisi_sag":round(dirsek_sag, 1),
        "diz_acisi_sol":  round(diz_sol,    1),
        "diz_acisi_sag":  round(diz_sag,    1),
        "boyun_egimi":    round(boyun_egimi, 1),
    }


# ── Basit OWAS sınıflandırması (Adım 2'de detaylanacak) ───────────────────
def simple_owas(angles):
    """
    Açı değerlerinden ham OWAS girdi sınıflarını üretir.
    Not: Buradaki sırt skoru eşikleri (<10, <20 vs.) projenin kendi hassas limitleridir.
    Standart OWAS'ta (<20° hafif, 20-45° aşırı) belirtilir; tezde bu adaptasyon açıklanmalıdır.
    
    sırt: 1=dik, 2=hafif eğim (<20°), 3=aşırı eğim (20-45°), 4=çarpık
    kollar: 1=her ikisi aşağı, 2=biri omuz hizasında (>60°), 3=her ikisi yukarı
    bacaklar: 1=oturma, 2=ayakta (diz>160°), 3=tek bacak, 4=çömelme (diz<90°)
    """
    bel  = angles["bel_egimi"]
    omuz = max(angles["omuz_acisi_sol"], angles["omuz_acisi_sag"])
    diz  = min(angles["diz_acisi_sol"],  angles["diz_acisi_sag"])

    sirt = 1 if bel < 10 else (2 if bel < 20 else (3 if bel < 45 else 4))

    if omuz < 60:
        kollar = 1
    elif omuz < 100:
        kollar = 2
    else:
        kollar = 3

    if diz > 160:
        bacaklar = 2   # ayakta
    elif diz > 90:
        bacaklar = 3   # hafif çömelme
    else:
        bacaklar = 4   # tam çömelme

    return {"sirt": sirt, "kollar": kollar, "bacaklar": bacaklar, "yuk_kg": 0}


# ── Risk seviyesi metni ────────────────────────────────────────────────────
def risk_label(owas):
    """
    OWAS skorlarına göre genel risk seviyesi döndürür.
    Not: bacaklar=2 (normal ayakta duruş) ve bacaklar=1 (oturma) güvenli kabul edilir;
    risk skoru sırt ve kollar üzerinden ağırlıklı hesaplanır.
    """
    sirt   = owas["sirt"]
    kollar = owas["kollar"]
    bacak  = owas["bacaklar"]

    # Ayakta duruş (bacaklar=2) normal — onu 1 gibi say
    bacak_adj = 1 if bacak == 2 else bacak

    max_score = max(sirt, kollar, bacak_adj)
    labels = {1: "Güvenli ✅", 2: "Dikkat ⚠️", 3: "Tehlikeli 🔴", 4: "Çok Tehlikeli 🚨"}
    return labels.get(max_score, "Bilinmiyor")


# ── Landmark listesini dict'e çevir ───────────────────────────────────────
def landmarks_to_dict(landmarks):
    """33 MediaPipe landmark'ını isimli dict formatına çevirir."""
    result = {}
    for lm_enum in LM:
        lm = landmarks[lm_enum.value]
        result[lm_enum.name] = {
            "x":   round(lm.x,          4),
            "y":   round(lm.y,          4),
            "z":   round(lm.z,          4),
            "vis": round(lm.visibility, 3),
        }
    return result


# ── Ana işlem döngüsü ──────────────────────────────────────────────────────
def run(source, debug_interval=30, show_window=False):
    """
    Ana döngü: kaynak aç, her frame'de pose analiz et, JSON üret.
    source: 0 (webcam) veya dosya yolu
    debug_interval: kaç frame'de bir konsola yaz
    show_window: görsel pencere aç/kapa
    """
    # Webcam mı dosya mı?
    cap_source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(cap_source)

    if not cap.isOpened():
        print(f"[HATA] Kaynak açılamadı: {source}")
        sys.exit(1)

    fps_target  = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_id    = 0
    start_time  = time.time()

    print(f"\n{'='*60}")
    print(f"  ISG Dijital İkiz — Adım 1: Algılama Katmanı")
    print(f"  Kaynak : {source}")
    print(f"  FPS    : {fps_target:.0f}")
    print(f"  Çıkmak için 'q' tuşuna bas")
    print(f"{'='*60}\n")

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,          # 0=hız, 1=denge, 2=doğruluk
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("\n[BİTTİ] Video sona erdi veya frame okunamadı.")
                break

            frame_id  += 1
            ts_ms      = int((time.time() - start_time) * 1000)

            # BGR → RGB (MediaPipe RGB ister)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            if results.pose_landmarks:
                lms    = results.pose_landmarks.landmark
                angles = compute_joint_angles(lms)
                owas   = simple_owas(angles)
                risk   = risk_label(owas)

                # JSON paketi
                payload = {
                    "frame_id":    frame_id,
                    "timestamp_ms": ts_ms,
                    "landmarks":   landmarks_to_dict(lms),
                    "joint_angles": angles,
                    "owas_inputs": owas,
                    "risk":        risk,
                }

                # Debug çıktısı (her N frame'de bir)
                if frame_id % debug_interval == 0:
                    print(
                        f"Frame {frame_id:4d} | "
                        f"Bel: {angles['bel_egimi']:5.1f}° | "
                        f"Sol Omuz: {angles['omuz_acisi_sol']:5.1f}° | "
                        f"Sağ Omuz: {angles['omuz_acisi_sag']:5.1f}° | "
                        f"Diz (min): {min(angles['diz_acisi_sol'], angles['diz_acisi_sag']):5.1f}° | "
                        f"Risk: {risk}"
                    )

                # Görsel: iskelet + risk etiketi
                if show_window:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                    )
                    # Risk etiketi sol üst köşeye
                    color = (0, 200, 0) if "Güvenli" in risk else \
                            (0, 165, 255) if "Dikkat" in risk else \
                            (0, 0, 220)
                    cv2.putText(frame, risk, (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    cv2.putText(frame, f"Bel: {angles['bel_egimi']:.1f} deg",
                                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220,220,220), 1)
                    cv2.putText(frame, f"Frame: {frame_id}",
                                (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)

            else:
                if frame_id % debug_interval == 0:
                    print(f"Frame {frame_id:4d} | Kişi tespit edilemedi")
                payload = {"frame_id": frame_id, "timestamp_ms": ts_ms,
                           "landmarks": None, "joint_angles": None,
                           "owas_inputs": None, "risk": "Tespit Yok"}

            if show_window:
                cv2.imshow("ISG Dijital İkiz — Adım 1", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n[KULLANICI] Çıkış istendi.")
                    break

    cap.release()
    if show_window:
        cv2.destroyAllWindows()
    print("\nOturum tamamlandı.")
    return payload   # son frame'in payload'ını döndür (test için)


# ── CLI giriş noktası ──────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ISG Dijital İkiz — Adım 1: MediaPipe Pose Algılama"
    )
    parser.add_argument(
        "--source", default="0",
        help="Kaynak: 0=webcam, video.mp4=dosya"
    )
    parser.add_argument(
        "--debug-interval", type=int, default=30,
        help="Kaç frame'de bir konsola yaz (varsayılan: 30)"
    )
    parser.add_argument(
        "--show-window", action="store_true",
        help="Görsel pencereyi aç (sunucu ortamında çökmeyi önlemek için varsayılan olarak kapalıdır)"
    )
    args = parser.parse_args()

    run(
        source=args.source,
        debug_interval=args.debug_interval,
        show_window=args.show_window,
    )
