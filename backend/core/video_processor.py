import cv2
import time
import threading
from datetime import datetime
import numpy as np
import os
from app.config import (
    CAMERA_URL, DEFAULT_ROI, VEHICLE_CONF_THRESHOLD, 
    PLATE_CONF_THRESHOLD, STORAGE_DIR
)
from core.detector import VehicleAndPlateDetector
from core.ocr_engine import OCREngine
from app.database import SessionLocal, Detection

class VideoProcessor:
    def __init__(self, ws_callback=None, stats_callback=None):
        self.ws_callback = ws_callback
        self.stats_callback = stats_callback
        self.detector = VehicleAndPlateDetector()
        self.ocr_engine = OCREngine()
        
        # Estado dinámico
        self.camera_url = CAMERA_URL
        self.roi = DEFAULT_ROI
        self.running = False
        self.reset_model_pending = False
        
        # Frame actual con overlays (para el feed MJPEG)
        self.latest_frame = None
        self.lock = threading.Lock()
        self.thread = None
        self.cap = None

        # Memoria de tracking para evitar lecturas duplicadas
        # Estructura: { track_id: { "plate": "AA123BB", "confidence": 0.85, "frames_seen": 5, "logged": False } }
        self.track_history = {}

        # Contadores de vehículos avistados
        self.counted_ids = set()
        self.vehicle_counts = {
            "truck": 0,
            "car": 0,
            "bus": 0,
            "motorcycle": 0,
            "bicycle": 0,
            "person": 0,
            "total": 0
        }
        
    def start(self):
        """Inicia el hilo de procesamiento."""
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._run_loop, daemon=True)
            self.thread.start()
            print("[VideoProcessor] Hilo iniciado.")

    def stop(self):
        """Detiene el hilo de procesamiento."""
        self.running = False
        if self.thread:
            self.thread.join()
            print("[VideoProcessor] Hilo detenido.")

    def update_settings(self, camera_url=None, roi=None):
        """Actualiza la cámara o el ROI al vuelo."""
        reconnect = False
        with self.lock:
            if camera_url is not None and camera_url != self.camera_url:
                self.camera_url = camera_url
                reconnect = True
                self.reset_model_pending = True
            if roi is not None:
                self.roi = roi
            # Limpiar memoria de tracks y contadores
            self.track_history.clear()
            self.counted_ids.clear()
            self.vehicle_counts = {k: 0 for k in self.vehicle_counts}
            
        if reconnect:
            with self.lock:
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
        print(f"[VideoProcessor] Configuración actualizada. Reconnect: {reconnect}")

    def get_latest_frame_bytes(self):
        """Retorna el frame actual codificado en JPEG para streaming HTTP."""
        with self.lock:
            if self.latest_frame is None:
                return None
            success, jpeg = cv2.imencode('.jpg', self.latest_frame)
            if not success:
                return None
            return jpeg.tobytes()

    def _is_inside_roi(self, point, roi_pts):
        """Verifica si un punto (x, y) está dentro del polígono del ROI."""
        return cv2.pointPolygonTest(roi_pts, point, False) >= 0

    def _save_images(self, frame, vehicle_bbox, plate_bbox, plate_text):
        """Guarda la foto del vehículo y de la patente recortada."""
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_plate = plate_text if plate_text else "UNKNOWN"
        
        # Rutas de almacenamiento
        vehicle_filename = f"vehicle_{safe_plate}_{timestamp_str}.jpg"
        plate_filename = f"plate_{safe_plate}_{timestamp_str}.jpg"
        
        vehicle_path = STORAGE_DIR / "vehicles" / vehicle_filename
        plate_path = STORAGE_DIR / "plates" / plate_filename

        h, w = frame.shape[:2]
        
        # Recortar e imagen del vehículo (con margen de seguridad)
        vx1, vy1, vx2, vy2 = vehicle_bbox
        vx1, vy1 = max(0, vx1 - 10), max(0, vy1 - 10)
        vx2, vy2 = min(w, vx2 + 10), min(h, vy2 + 10)
        vehicle_crop = frame[vy1:vy2, vx1:vx2]

        # Recortar patente (el bbox de la patente viene relativo al recorte del vehículo,
        # lo convertimos a absoluto respecto al frame completo)
        px1, py1, px2, py2 = plate_bbox
        abs_px1 = vx1 + px1
        abs_py1 = vy1 + py1
        abs_px2 = vx1 + px2
        abs_py2 = vy1 + py2
        abs_px1, abs_py1 = max(0, abs_px1), max(0, abs_py1)
        abs_px2, abs_py2 = min(w, abs_px2), min(h, abs_py2)
        plate_crop = frame[abs_py1:abs_py2, abs_px1:abs_px2]

        # Guardar archivos
        if vehicle_crop.size > 0:
            cv2.imwrite(str(vehicle_path), vehicle_crop)
        if plate_crop.size > 0:
            cv2.imwrite(str(plate_path), plate_crop)

        return f"vehicles/{vehicle_filename}", f"plates/{plate_filename}"

    def _log_detection(self, plate, raw_plate, conf, vehicle_class, vehicle_path, plate_path):
        """Guarda el registro en la base de datos SQLite."""
        db = SessionLocal()
        try:
            db_detection = Detection(
                plate_text=plate,
                original_plate_text=raw_plate,
                confidence=float(conf),
                vehicle_class=vehicle_class,
                vehicle_image_path=vehicle_path,
                plate_image_path=plate_path,
                verified=False
            )
            db.add(db_detection)
            db.commit()
            db.refresh(db_detection)
            
            # Formatear retorno para enviar por WebSocket
            detection_data = {
                "id": db_detection.id,
                "timestamp": db_detection.timestamp.isoformat(),
                "plate_text": db_detection.plate_text,
                "original_plate_text": db_detection.original_plate_text,
                "confidence": db_detection.confidence,
                "vehicle_class": db_detection.vehicle_class,
                "vehicle_image_path": db_detection.vehicle_image_path,
                "plate_image_path": db_detection.plate_image_path,
                "verified": db_detection.verified
            }
            
            # Enviar notificación por WebSocket
            if self.ws_callback:
                self.ws_callback(detection_data)
                
            print(f"[VideoProcessor] Patente guardada y notificada: {plate} ({conf*100:.1f}%)")
        except Exception as e:
            print(f"[VideoProcessor Error] No se pudo guardar la detección: {str(e)}")
        finally:
            db.close()

    def _run_loop(self):
        """Bucle principal de procesamiento de frames."""
        print(f"[VideoProcessor] Conectando a la cámara: {self.camera_url}")
        
        while self.running:
            # Reintentar conexión si falla o se corta
            with self.lock:
                url = self.camera_url
                
            # Si es un link de YouTube, resolver la URL real de streaming usando yt-dlp
            if "youtube.com" in url or "youtu.be" in url:
                print(f"[VideoProcessor] Resolviendo stream de YouTube para: {url}")
                try:
                    import yt_dlp
                    ydl_opts = {
                        'format': 'best',
                        'quiet': True,
                        'no_warnings': True,
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(url, download=False)
                        resolved_url = info.get('url')
                        if not resolved_url and 'formats' in info:
                            resolved_url = info['formats'][-1]['url']
                        if resolved_url:
                            print(f"[VideoProcessor] Stream de YouTube resuelto correctamente.")
                            url = resolved_url
                        else:
                            print("[VideoProcessor Error] No se encontraron formatos de streaming en YouTube.")
                except Exception as e:
                    print(f"[VideoProcessor Error] Fallo al resolver enlace de YouTube: {str(e)}")
                    time.sleep(5)
                    continue

            with self.lock:
                self.cap = cv2.VideoCapture(url)
                cap = self.cap
                
            if not cap.isOpened():
                print(f"[VideoProcessor Error] No se pudo abrir {url}. Reintentando en 5s...")
                time.sleep(5)
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            delay = 1.0 / fps if fps > 0 else 0.03

            while self.running:
                # Verificar si fue liberado externamente (por cambio de cámara)
                with self.lock:
                    if self.cap is None:
                        break
                        
                ret, frame = cap.read()
                if not ret:
                    print("[VideoProcessor Warning] Fin de stream o error de lectura.")
                    break

                try:
                    h, w = frame.shape[:2]
                    
                    # Verificar si se solicitó reset del modelo
                    should_reset = False
                    with self.lock:
                        if self.reset_model_pending:
                            self.reset_model_pending = False
                            should_reset = True
                    
                    if should_reset:
                        try:
                            from ultralytics import YOLO
                            self.detector.vehicle_model = YOLO(self.detector.vehicle_model_path)
                            print("[VideoProcessor] Modelo YOLO re-inicializado correctamente por solicitud.")
                        except Exception as e:
                            print(f"[VideoProcessor Error] No se pudo re-inicializar el modelo YOLO: {str(e)}")

                    # Obtener el ROI actual protegido por lock
                    with self.lock:
                        current_roi = self.roi
                    
                    # Convertir ROI normalizado a píxeles
                    roi_pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in current_roi], np.int32)

                    # 1. Ejecutar Inferencia de Vehículos con YOLO Tracking
                    # Usar persist=True para habilitar tracking multiobjeto (ByteTrack)
                    try:
                        # Usamos track() de ultralytics YOLO
                        track_results = self.detector.vehicle_model.track(
                            frame, persist=True, verbose=False, conf=VEHICLE_CONF_THRESHOLD
                        )[0]
                    except Exception as e:
                        print(f"[VideoProcessor Warning] Fallo en YOLO track: {str(e)}. Re-inicializando modelo YOLO...")
                        try:
                            from ultralytics import YOLO
                            self.detector.vehicle_model = YOLO(self.detector.vehicle_model_path)
                            # Re-intentar con normal predict como fallback para este frame
                            track_results = self.detector.vehicle_model(frame, verbose=False)[0]
                        except Exception as e2:
                            print(f"[VideoProcessor Error] Fallo crítico en inferencia fallback de YOLO: {str(e2)}")
                            continue

                    # Dibujar ROI en el frame de salida (Color azul traslúcido)
                    overlay = frame.copy()
                    cv2.polylines(overlay, [roi_pts], isClosed=True, color=(255, 0, 0), thickness=2)
                    cv2.fillPoly(overlay, [roi_pts], color=(255, 0, 0))
                    # Mezclar overlay para transparencia
                    frame_out = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
                    cv2.polylines(frame_out, [roi_pts], isClosed=True, color=(255, 120, 0), thickness=2)

                    active_track_ids = set()

                    if track_results.boxes is not None:
                        for box in track_results.boxes:
                            class_id = int(box.cls[0])
                            # Solo procesamos si es un vehículo de interés
                            if class_id not in self.detector.vehicle_classes:
                                continue

                            # Obtener Bounding Box del vehículo
                            vx1, vy1, vx2, vy2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            
                            # Obtener ID de track (si está disponible, si no creamos uno temporal basado en coordenadas)
                            track_id = int(box.id[0]) if box.id is not None else None
                            
                            # Definir punto de control del vehículo: el centro de la base del box (ruedas/paragolpes trasero)
                            control_point = ((vx1 + vx2) // 2, vy2)
                            
                            # Verificar si el vehículo está dentro del ROI
                            inside_roi = self._is_inside_roi(control_point, roi_pts)
                            
                            # Dibujar recuadro de vehículo (Color naranja si está fuera del ROI, verde si está dentro)
                            color = (0, 255, 0) if inside_roi else (0, 165, 255)
                            cv2.rectangle(frame_out, (vx1, vy1), (vx2, vy2), color, 2)
                            
                            label = f"{track_results.names[class_id]} ID:{track_id} {conf:.2f}"
                            cv2.putText(frame_out, label, (vx1, vy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                            # Si está en el ROI y tiene ID de tracking
                            if inside_roi and track_id is not None:
                                active_track_ids.add(track_id)
                                
                                # Contar vehículo si no se ha contado antes
                                if track_id not in self.counted_ids:
                                    self.counted_ids.add(track_id)
                                    cls_name = track_results.names[class_id]
                                    if cls_name in self.vehicle_counts:
                                        self.vehicle_counts[cls_name] += 1
                                    else:
                                        self.vehicle_counts["car"] += 1
                                    self.vehicle_counts["total"] += 1
                                    print(f"[VideoProcessor] Contado {cls_name} (ID: {track_id}). Total: {self.vehicle_counts['total']}")
                                    
                                    # Emitir estadísticas actualizadas
                                    if self.stats_callback:
                                        self.stats_callback({
                                            "type": "stats",
                                            "counted": self.vehicle_counts
                                        })
                                
                                # Inicializar memoria para el track
                                if track_id not in self.track_history:
                                    self.track_history[track_id] = {
                                        "best_plate": "",
                                        "best_raw_plate": "",
                                        "best_conf": 0.0,
                                        "attempts": 0,
                                        "logged": False,
                                        "bbox": [vx1, vy1, vx2, vy2],
                                        "plate_bbox": None,
                                        "vehicle_class": track_results.names[class_id]
                                    }
                                
                                history = self.track_history[track_id]

                                # Si no ha sido registrado en DB aún y tenemos intentos disponibles
                                # Limitamos a un máximo de 15 intentos de lectura por vehículo para no sobrecargar el OCR
                                if not history["logged"] and history["attempts"] < 15:
                                    # Recortar vehículo del frame original
                                    vehicle_crop = frame[vy1:vy2, vx1:vx2]
                                    
                                    # Detectar patente en el recorte
                                    plate_crop, p_bbox = self.detector.detect_plate(vehicle_crop, conf_threshold=PLATE_CONF_THRESHOLD)
                                    
                                    if plate_crop is not None:
                                        # Leer patente usando OCR
                                        corrected_p, raw_p, ocr_conf = self.ocr_engine.read_plate(plate_crop)
                                        
                                        # Si el texto leído es válido
                                        if corrected_p and len(corrected_p) >= 6:
                                            history["attempts"] += 1
                                            
                                            # Es un formato argentino válido?
                                            is_valid = self.ocr_engine.validate_plate(corrected_p)
                                            
                                            # Priorizamos lecturas con formato válido y mayor confianza
                                            weight = 1.3 if is_valid else 1.0
                                            adjusted_conf = ocr_conf * weight
                                            
                                            if adjusted_conf > history["best_conf"]:
                                                history["best_plate"] = corrected_p
                                                history["best_raw_plate"] = raw_p
                                                history["best_conf"] = ocr_conf
                                                history["plate_bbox"] = p_bbox
                                                history["vehicle_bbox"] = [vx1, vy1, vx2, vy2]
                                                
                                                # Guardar temporalmente el recorte de mejor calidad en RAM
                                                history["best_plate_crop"] = plate_crop.copy()
                                                history["best_vehicle_crop"] = vehicle_crop.copy()
                                                
                                        # Si llegamos a buena confianza o al límite de intentos, persistimos
                                        # Si tenemos una patente válida con confianza > 75%, guardamos ya mismo!
                                        # De lo contrario, guardamos al acumular 10 lecturas
                                        best_plate = history["best_plate"]
                                        if best_plate and history["best_conf"] >= 0.75 and self.ocr_engine.validate_plate(best_plate):
                                            self._persist_and_log_track(track_id, frame)

                    # Limpieza de memoria de tracking:
                    # Si un vehículo ya no está en la zona activa (se fue de la pantalla o pasó la balanza),
                    # y tenía una patente leída pero no persistida, la registramos.
                    for old_track_id in list(self.track_history.keys()):
                        if old_track_id not in active_track_ids:
                            hist = self.track_history[old_track_id]
                            if not hist["logged"] and hist["best_plate"]:
                                self._persist_and_log_track(old_track_id, frame)
                            # Eliminar de RAM después de un tiempo para no llenar la memoria
                            if old_track_id not in active_track_ids:
                                del self.track_history[old_track_id]

                    # 2. Guardar frame procesado en latest_frame para streaming
                    with self.lock:
                        self.latest_frame = frame_out

                except Exception as e:
                    print(f"[VideoProcessor Error] Error en procesamiento del frame: {str(e)}")

                # Controlar la velocidad del bucle según los FPS del video
                time.sleep(delay)

            cap.release()
            
    def _persist_and_log_track(self, track_id, original_frame):
        """Guarda la lectura del track de forma definitiva en la DB e imágenes."""
        hist = self.track_history[track_id]
        hist["logged"] = True
        
        # Guardar imágenes de mejor calidad
        v_path, p_path = self._save_images(
            original_frame, 
            hist["vehicle_bbox"], 
            hist["plate_bbox"], 
            hist["best_plate"]
        )
        
        # Guardar en Base de Datos
        self._log_detection(
            plate=hist["best_plate"],
            raw_plate=hist["best_raw_plate"],
            conf=hist["best_conf"],
            vehicle_class=hist.get("vehicle_class", "car"),
            vehicle_path=v_path,
            plate_path=p_path
        )
