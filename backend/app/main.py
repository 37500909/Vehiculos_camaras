import os
import json
import asyncio
from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from datetime import datetime
from typing import List

from app.config import STORAGE_DIR, CAMERA_URL, DEFAULT_ROI
from app.database import init_db, get_db, Detection
from app.schemas import DetectionOut, DetectionUpdate, SettingsUpdate
from core.video_processor import VideoProcessor

# Inicializar Base de Datos
init_db()

app = FastAPI(title="ANPR Argentina API", version="1.0.0")

# CORS config
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Para desarrollo permitimos todo, luego se puede restringir
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir carpeta de imágenes estáticas (para mostrar fotos de vehículos y patentes en el frontend)
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")


# Administrador de conexiones WebSocket
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WebSocket] Cliente conectado. Conexiones activas: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        print(f"[WebSocket] Cliente desconectado. Conexiones activas: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                # Si falla, posiblemente la conexión se cerró
                pass

manager = ConnectionManager()

main_loop = None

# Callback para el procesador de video
def on_new_detection(detection_data: dict):
    global main_loop
    if main_loop and main_loop.is_running():
        asyncio.run_coroutine_threadsafe(manager.broadcast(detection_data), main_loop)

def on_stats_update(stats_data: dict):
    # Enviar estadísticas por WebSocket
    global main_loop
    if main_loop and main_loop.is_running():
        asyncio.run_coroutine_threadsafe(manager.broadcast(stats_data), main_loop)

# Instanciar el procesador de video de fondo
video_processor = VideoProcessor(ws_callback=on_new_detection, stats_callback=on_stats_update)

@app.on_event("startup")
async def startup_event():
    global main_loop
    main_loop = asyncio.get_running_loop()
    # Iniciar procesamiento de video
    video_processor.start()

@app.on_event("shutdown")
async def shutdown_event():
    # Detener procesamiento de video
    video_processor.stop()


# --- ENDPOINTS ---

# 1. Endpoint para Streaming MJPEG (Feed de Video en Vivo)
def gen_frames(processor: VideoProcessor):
    while True:
        frame_bytes = processor.get_latest_frame_bytes()
        if frame_bytes is None:
            # Mandar un frame negro o esperar si no hay cámara activa
            time_bytes = b""
            asyncio.run(asyncio.sleep(0.05))
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        # Limitar la tasa de streaming a unos 25 FPS
        import time
        time.sleep(0.04)

@app.get("/api/video_feed")
def get_video_feed():
    return StreamingResponse(
        gen_frames(video_processor),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

# 2. Historial de Detecciones
@app.get("/api/detections", response_model=List[DetectionOut])
def list_detections(db: Session = Depends(get_db)):
    # Retornar ordenados por fecha descendente (últimos primero)
    return db.query(Detection).order_by(Detection.timestamp.desc()).all()

# 3. Editar/Verificar Patente
@app.put("/api/detections/{detection_id}", response_model=DetectionOut)
def update_detection(detection_id: int, payload: DetectionUpdate, db: Session = Depends(get_db)):
    db_detection = db.query(Detection).filter(Detection.id == detection_id).first()
    if not db_detection:
        raise HTTPException(status_code=404, detail="Detección no encontrada")
    
    db_detection.plate_text = payload.plate_text.upper().strip()
    db_detection.verified = payload.verified
    db_detection.verified_at = datetime.utcnow()
    
    db.commit()
    db.refresh(db_detection)
    return db_detection

# 3.5. Obtener Estadísticas de Tráfico
@app.get("/api/stats")
def get_stats(db: Session = Depends(get_db)):
    db_count = db.query(Detection).count()
    return {
        "counted": video_processor.vehicle_counts,
        "db_detections": db_count
    }

# 4. Obtener Configuración Actual
@app.get("/api/settings")
def get_settings():
    return {
        "camera_url": video_processor.camera_url,
        "roi": video_processor.roi
    }

# 5. Modificar Configuración al vuelo
@app.put("/api/settings")
def update_settings(payload: SettingsUpdate):
    video_processor.update_settings(
        camera_url=payload.camera_url,
        roi=payload.roi
    )
    return {"status": "ok", "message": "Configuración actualizada correctamente."}

# 6. WebSocket para suscripción en vivo
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Mantener conexión abierta, escuchar latidos de ser necesario
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
