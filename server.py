"""
ISG Dijital İkiz Sistemi — Adım 2: YOLO Entegrasyonu ve WebSocket Backend
Görev: YOLOv8 ile çoklu kişi tespiti, MediaPipe ile poz analizi ve WebSocket üzerinden canlı JSON yayını.
"""

import cv2
import asyncio
import time
import numpy as np
import threading
import argparse
import os
import shutil

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from ultralytics import YOLO
import mediapipe as mp

from pose_capture import compute_joint_angles, simple_owas, risk_label, LM
from llm_agent import get_ai_insight
from database import log_risk, get_recent_logs, get_analytics_stats

app = FastAPI(title="ISG Dijital İkiz Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# YOLOv8 nano modelini yükle (çok hızlıdır)
model = YOLO("yolov8n.pt")
mp_pose = mp.solutions.pose

# En son işlenen frame'in payload'ını saklayacağımız global değişken
latest_payload = None
latest_jpeg = None
# Bağlı WebSocket istemcilerini tuttuğumuz set
connected_clients = set()

# Video akışını yönetmek için global değişkenler
stop_processing = False
processor_thread = None
active_pose_estimators = {}
smoothed_boxes = {} # Jitter engellemek için EMA (Exponential Moving Average) sözlüğü

def get_pose_estimator(track_id):
    if track_id not in active_pose_estimators:
        active_pose_estimators[track_id] = mp_pose.Pose(
            static_image_mode=False,  # Titremeleri engeller (Temporal smoothing)
            model_complexity=2,       # En yüksek doğruluk
            enable_segmentation=False,
            min_detection_confidence=0.7, # Daha stabil algılama
            min_tracking_confidence=0.7   # Daha stabil takip
        )
    return active_pose_estimators[track_id]

async def send_loop(websocket: WebSocket):
    while True:
        if latest_payload:
            await websocket.send_json({"type": "stream", "data": latest_payload})
        await asyncio.sleep(0.033)

async def receive_loop(websocket: WebSocket):
    while True:
        try:
            msg = await websocket.receive_json()
            if msg.get("action") == "analyze_ai":
                job_type = msg.get("job_type", "Genel İSG")
                if latest_payload and latest_payload["people"]:
                    p = latest_payload["people"][0]
                    # LLM analizi uzun sürdüğü için asyncio.to_thread ile arka planda çalıştırıyoruz
                    insight = await asyncio.to_thread(get_ai_insight, p["risk"], p["joint_angles"], p["owas_inputs"], job_type)
                    if insight:
                        await websocket.send_json({"type": "ai_insight", "data": insight})
        except WebSocketDisconnect:
            break
        except Exception as e:
            print("WS Receive Hatası:", e)
            break

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Frontend (Adım 3) buraya bağlanıp saniyede ~30 kez JSON verisini çekecek ve AI komutu gönderecek."""
    await websocket.accept()
    connected_clients.add(websocket)
    print(f"[BAĞLANTI] Yeni istemci bağlandı. Toplam: {len(connected_clients)}")
    
    t1 = asyncio.create_task(send_loop(websocket))
    t2 = asyncio.create_task(receive_loop(websocket))
    
    # Herhangi bir döngü biterse diğerini de sonlandır (örn. bağlantı koptuğunda)
    done, pending = await asyncio.wait([t1, t2], return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
        
    connected_clients.remove(websocket)
    print(f"[BAĞLANTI] İstemci ayrıldı. Toplam: {len(connected_clients)}")

@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    global stop_processing, processor_thread
    
    # Mevcut işleyiciyi durdur
    stop_processing = True
    if processor_thread and processor_thread.is_alive():
        processor_thread.join(timeout=2)
        
    # Yeni videoyu kaydet
    file_path = f"temp_video.mp4"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Yeni kaynakla başlat
    processor_thread = threading.Thread(target=process_video_loop, args=(file_path,), daemon=True)
    processor_thread.start()
    return {"status": "success", "message": "Video başarıyla yüklendi ve işleniyor"}

@app.post("/use_camera")
async def use_camera():
    global stop_processing, processor_thread
    
    stop_processing = True
    if processor_thread and processor_thread.is_alive():
        processor_thread.join(timeout=2)
        
    processor_thread = threading.Thread(target=process_video_loop, args=("0",), daemon=True)
    processor_thread.start()
    return {"status": "success", "message": "Kameraya geçildi"}

@app.post("/stop_camera")
async def stop_camera():
    global stop_processing, processor_thread, latest_payload
    
    stop_processing = True
    if processor_thread and processor_thread.is_alive():
        processor_thread.join(timeout=2)
        
    latest_payload = None
    return {"status": "success", "message": "Kamera kapatıldı"}

@app.get("/api/logs")
async def fetch_logs():
    return {"logs": get_recent_logs(limit=30)}

@app.get("/api/analytics")
async def fetch_analytics():
    return get_analytics_stats()

def generate_frames():
    global latest_jpeg, stop_processing
    while True:
        if stop_processing:
            break
        if latest_jpeg is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_jpeg + b'\r\n')
        time.sleep(0.033)

@app.get("/video_feed")
async def video_feed():
    """YOLO bbox'ları çizilmiş canlı MJPEG video akışı"""
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

def adjust_landmarks_to_global(landmarks, crop_x0, crop_y0, crop_size, orig_w, orig_h):
    """
    Kare (square) crop içindeki normalize MediaPipe landmarklarını,
    orijinal tam karedeki normalize koordinatlara (0-1 arası) çevirir.
    Frontend'de avatarın ekrandaki doğru yerini bulabilmesi için bu şarttır.
    """
    global_landmarks = {}
    
    for lm_enum in LM:
        lm = landmarks.landmark[lm_enum.value]
        # Crop içerisindeki piksel konumu
        orig_px_x = crop_x0 + (lm.x * crop_size)
        orig_px_y = crop_y0 + (lm.y * crop_size)
        
        # Orijinal tam resme göre normalize edilmiş durumu (0.0 - 1.0)
        global_landmarks[lm_enum.name] = {
            "x": float(round(orig_px_x / orig_w, 4)),
            "y": float(round(orig_px_y / orig_h, 4)),
            "z": float(round(lm.z, 4)), 
            "vis": float(round(lm.visibility, 3))
        }
    return global_landmarks

def process_video_loop(source):
    """Kamera veya videoyu okuyup YOLO ve MediaPipe zincirini çalıştıran arkaplan thread'i."""
    global latest_payload, stop_processing, active_pose_estimators
    
    stop_processing = False
    cap_source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frame_id = 0
    start_time = time.time()
    
    # DB Throttling: saniyede bir log atmak için takip
    last_log_time = {} 
    
    print(f"[BİLGİ] Video işleme motoru başlatıldı. Kaynak: {source}")
    
    while cap.isOpened():
        if stop_processing:
            print(f"[BİLGİ] Akış durduruldu: {source}")
            break
            
        ret, frame = cap.read()
        if not ret:
            print("[BİLGİ] Video sona erdi veya frame alınamadı.")
            # Eğer video dosya ise başa saralım (Sürekli Loop)
            if not str(source).isdigit():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break
                
        frame_id += 1
        ts_ms = int((time.time() - start_time) * 1000)
        
        # 1. YOLO ile kişileri ve nesneleri tespit et
        # COCO Sınıfları: 0=Person, 24=Backpack, 41=Cup, 56=Chair, 63=Laptop, 67=Cell Phone, vb. (Fabrika nesneleri için temsili)
        results = model.track(frame, classes=[0, 24, 28, 39, 41, 56, 63, 67], persist=True, verbose=False, tracker="bytetrack.yaml")
        
        people_data = []
        objects_data = []
        current_track_ids = []
        
        for r in results:
            if r.boxes.id is None:
                continue # Takip edilemediyse atla
                
            boxes = r.boxes.xyxy.cpu().numpy()
            track_ids = r.boxes.id.int().cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()
            cls_ids = r.boxes.cls.int().cpu().tolist()
            
            for box, track_id, conf, cls_id in zip(boxes, track_ids, confs, cls_ids):
                if conf < 0.5:
                    continue # Düşük güvenilirlikli tespitleri atla
                    
                x1, y1, x2, y2 = box
                
                if cls_id != 0:
                    # Nesne ise nesne listesine ekle
                    obj_name = model.names[cls_id]
                    objects_data.append({
                        "id": track_id,
                        "name": obj_name,
                        "bbox": [int(x1), int(y1), int(x2), int(y2)]
                    })
                    continue
                
                # Kişi ise MediaPipe için devam et
                current_track_ids.append(track_id)
                
                # Jitter (Titreme) Önleyici: YOLO Box Smoothing (EMA)
                # Kutu titrerse crop titrer, crop titrerse MediaPipe sapıtır.
                alpha = 0.2 # 0.2 = %80 eski konum, %20 yeni konum (Pürüzsüzleştirme)
                if track_id in smoothed_boxes:
                    old_box = smoothed_boxes[track_id]
                    box = [old_box[i] * (1 - alpha) + box[i] * alpha for i in range(4)]
                smoothed_boxes[track_id] = box
                x1, y1, x2, y2 = box
                
                # 2. Kare (square) crop oluştur (MediaPipe için aspect ratio bozulmasın)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                w, h = x2 - x1, y2 - y1
                size = max(w, h) * 1.2 # %20 padding payı ekleyelim
                
                crop_x0 = int(cx - size / 2)
                crop_y0 = int(cy - size / 2)
                crop_x1 = int(cx + size / 2)
                crop_y1 = int(cy + size / 2)
                
                # Sınırları koruyarak güvenli bir şekilde orijinal kareden keselim
                crop_w = crop_x1 - crop_x0
                crop_h = crop_y1 - crop_y0
                crop_img = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
                
                src_x0, src_y0 = max(0, crop_x0), max(0, crop_y0)
                src_x1, src_y1 = min(orig_w, crop_x1), min(orig_h, crop_y1)
                
                dst_x0, dst_y0 = src_x0 - crop_x0, src_y0 - crop_y0
                dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)
                
                if src_x1 > src_x0 and src_y1 > src_y0:
                    crop_img[dst_y0:dst_y1, dst_x0:dst_x1] = frame[src_y0:src_y1, src_x0:src_x1]
                
                # 3. MediaPipe ile Crop üzerinde pose analizi yap
                rgb_crop = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
                
                pose = get_pose_estimator(track_id)
                mp_results = pose.process(rgb_crop)
                
                if mp_results.pose_landmarks and mp_results.pose_world_landmarks:
                    # pose_capture içindeki açi hesabı fonksiyonuna crop normalize (.x, .y) 
                    # koordinatları gönderilir, açılar scale bağımsızdır değişmez.
                    angles = compute_joint_angles(mp_results.pose_landmarks.landmark)
                    owas = simple_owas(angles)
                    risk = risk_label(owas)
                    
                    # Ancak frontend (Kalidokit 3D) için global koordinatlara çevirmeliyiz
                    global_lms = adjust_landmarks_to_global(
                        mp_results.pose_landmarks, crop_x0, crop_y0, crop_w, orig_w, orig_h
                    )
                    
                    # 3D Gerçek Dünya Koordinatları (Kalidokit Avatarı için hayati önem taşır)
                    world_lms = {}
                    for lm_enum in LM:
                        lm = mp_results.pose_world_landmarks.landmark[lm_enum.value]
                        world_lms[lm_enum.name] = {
                            "x": float(round(lm.x, 4)),
                            "y": float(round(lm.y, 4)),
                            "z": float(round(lm.z, 4)),
                            "vis": float(round(lm.visibility, 3))
                        }
                    
                    # Veritabanına kaydet (Saniyede 1 kez logla)
                    current_time = time.time()
                    if current_time - last_log_time.get(track_id, 0) > 1.0:
                        log_risk(track_id, risk, owas, angles)
                        last_log_time[track_id] = current_time
                    
                    people_data.append({
                        "person_id": track_id,
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "landmarks": global_lms,
                        "world_landmarks": world_lms,
                        "joint_angles": angles,
                        "owas_inputs": owas,
                        "risk": risk
                    })

        # Ekrandan çıkan kişilerin MediaPipe nesnelerini temizle
        lost_tracks = set(active_pose_estimators.keys()) - set(current_track_ids)
        for t_id in lost_tracks:
            active_pose_estimators[t_id].close()
            del active_pose_estimators[t_id]
            if t_id in smoothed_boxes:
                del smoothed_boxes[t_id]

        # Tüm kişilerin ve nesnelerin tespit edildiği master payload
        latest_payload = {
            "frame_id": frame_id,
            "timestamp_ms": ts_ms,
            "people_count": len(people_data),
            "people": people_data,
            "objects": objects_data
        }
        
        # YOLO bounding box'ları frame üzerine çiz (video_feed için)
        for p in people_data:
            x1, y1, x2, y2 = p["bbox"]
            color = (0, 255, 0) if "Güvenli" in p["risk"] else (0, 165, 255) if "Dikkat" in p["risk"] else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{p['person_id']} {p['risk']}", (x1, max(20, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
        for obj in objects_data:
            x1, y1, x2, y2 = obj["bbox"]
            color = (255, 255, 0) # Nesneler için Sarı
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Obj: {obj['name']}", (x1, max(20, y1 - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            
        # Frame'i JPEG'e çevir ve global değişkene yaz
        ret_jpeg, buffer = cv2.imencode('.jpg', frame)
        if ret_jpeg:
            global latest_jpeg
            latest_jpeg = buffer.tobytes()
        
        # Eğer kaynak bir video dosyasıysa çok hızlı akmaması için FPS kilidi
        if not str(source).isdigit():
            time.sleep(1 / 30)

    # Döngü bittiğinde temizle
    for pose in active_pose_estimators.values():
        pose.close()
    active_pose_estimators.clear()
    smoothed_boxes.clear()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adım 2: YOLO + WebSocket Backend")
    parser.add_argument("--source", default="0", help="Kamera index veya video yolu (varsayılan: 0)")
    parser.add_argument("--port", type=int, default=8000, help="Websocket Portu (varsayılan: 8000)")
    args = parser.parse_args()
    
    # Görüntü işlemeyi arkada ayrı bir Thread olarak başlatıyoruz
    processor_thread = threading.Thread(
        target=process_video_loop, 
        args=(args.source,), 
        daemon=True
    )
    processor_thread.start()
    
    # FastAPI sunucusunu uvicorn ile başlatıyoruz
    print(f"[BAŞLATILIYOR] WebSocket sunucusu: ws://localhost:{args.port}/ws")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
