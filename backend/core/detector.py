import os
import urllib.request
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np

class VehicleAndPlateDetector:
    def __init__(self):
        self.models_dir = Path(__file__).resolve().parent.parent / "models"
        os.makedirs(self.models_dir, exist_ok=True)

        self.vehicle_model_path = "yolov8n.pt"  # Ultralytics la descarga sola
        self.plate_model_path = self.models_dir / "license_plate_detector.pt"

        # Descargar modelo de patentes de un repositorio comunitario estable si no existe
        self._ensure_plate_model()

        print("[Detector] Cargando modelos YOLO...")
        self.vehicle_model = YOLO(self.vehicle_model_path)
        try:
            self.plate_model = YOLO(str(self.plate_model_path))
            self.has_plate_model = True
            print("[Detector] Modelo de patentes cargado correctamente.")
        except Exception as e:
            print(f"[Detector Warning] No se pudo cargar el modelo de patentes: {str(e)}. Se usará detección por contornos como fallback.")
            self.has_plate_model = False

        # Clases de interés en COCO dataset (YOLO estándar):
        # 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
        self.vehicle_classes = [0, 1, 2, 3, 5, 7]

    def _ensure_plate_model(self):
        """Descarga un modelo pre-entrenado de patentes si no existe."""
        if not self.plate_model_path.exists():
            url = "https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8/raw/main/license_plate_detector.pt"
            print(f"[Detector] Descargando modelo de patentes desde {url}...")
            try:
                # Usar User-Agent para evitar bloqueos de descarga
                req = urllib.request.Request(
                    url, 
                    headers={'User-Agent': 'Mozilla/5.0'}
                )
                with urllib.request.urlopen(req) as response, open(self.plate_model_path, 'wb') as out_file:
                    out_file.write(response.read())
                print("[Detector] Descarga completada.")
            except Exception as e:
                print(f"[Detector Error] Error al descargar el modelo de patentes: {str(e)}")

    def detect_vehicles(self, frame: np.ndarray, conf_threshold: float = 0.5):
        """
        Detecta vehículos (camiones, autos, colectivos) en un frame.
        Retorna una lista de diccionarios con la info de la detección:
        [{'bbox': [x1, y1, x2, y2], 'class_name': 'truck', 'confidence': 0.85, 'class_id': 7}]
        """
        results = self.vehicle_model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])

            if class_id in self.vehicle_classes and conf >= conf_threshold:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_name = results.names[class_id]
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'class_name': class_name,
                    'confidence': conf,
                    'class_id': class_id
                })

        return detections

    def detect_plate(self, vehicle_crop: np.ndarray, conf_threshold: float = 0.35):
        """
        Detecta la patente dentro del recorte del vehículo.
        Retorna la imagen recortada de la patente o None si no encuentra ninguna.
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None, None

        if self.has_plate_model:
            try:
                results = self.plate_model(vehicle_crop, verbose=False)[0]
                best_box = None
                best_conf = 0.0

                for box in results.boxes:
                    conf = float(box.conf[0])
                    if conf >= conf_threshold and conf > best_conf:
                        best_conf = conf
                        best_box = map(int, box.xyxy[0])

                if best_box:
                    x1, y1, x2, y2 = best_box
                    # Asegurar límites dentro de la imagen
                    h, w = vehicle_crop.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    plate_crop = vehicle_crop[y1:y2, x1:x2]
                    if plate_crop.size > 0:
                        return plate_crop, [x1, y1, x2, y2]

            except Exception as e:
                print(f"[Detector Error] Error en inferencia de patente YOLO: {str(e)}")

        # Fallback: Detección tradicional por contornos si YOLO de patentes falla o no está cargado
        return self._detect_plate_contours(vehicle_crop)

    def _detect_plate_contours(self, vehicle_crop: np.ndarray):
        """
        Método de respaldo basado en OpenCV para encontrar rectángulos
        que cumplan la proporción aproximada de una patente en la mitad inferior del vehículo.
        """
        h, w = vehicle_crop.shape[:2]
        # Nos enfocamos en la mitad inferior del recorte del vehículo, que es donde suele estar la patente
        lower_half = vehicle_crop[int(h * 0.4):h, 0:w]
        
        gray = cv2.cvtColor(lower_half, cv2.COLOR_BGR2GRAY)
        # Binarización y detección de bordes
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blur, 50, 200)

        # Buscar contornos
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.018 * peri, True)

            # Buscamos un polígono de 4 lados (un rectángulo)
            if len(approx) == 4:
                x, y, w_box, h_box = cv2.boundingRect(approx)
                aspect_ratio = w_box / float(h_box)

                # La patente Mercosur/Tradicional tiene una relación de aspecto de ~2.5 a ~4.0
                if 2.0 <= aspect_ratio <= 5.0 and w_box > 40 and h_box > 10:
                    # Ajustar coordenadas al recorte original del vehículo
                    actual_y = y + int(h * 0.4)
                    plate_crop = vehicle_crop[actual_y:actual_y+h_box, x:x+w_box]
                    return plate_crop, [x, actual_y, x+w_box, actual_y+h_box]

        return None, None
