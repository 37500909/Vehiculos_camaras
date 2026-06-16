import cv2
import sys
import os

# Agregar directorio al path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.detector import VehicleAndPlateDetector
from core.ocr_engine import OCREngine

def main():
    print("[Test Inference] Iniciando prueba de inferencia local...")
    
    # 1. Cargar imagen de prueba
    image_path = "truck_with_plate.png"
    if not os.path.exists(image_path):
        print(f"Error: No se encontró la imagen {image_path}")
        return
        
    frame = cv2.imread(image_path)
    print(f"[Test Inference] Imagen de prueba cargada. Tamaño: {frame.shape}")

    # 2. Inicializar detector y OCR
    detector = VehicleAndPlateDetector()
    ocr = OCREngine()

    # 3. Detectar vehículos
    print("[Test Inference] Detectando vehículos...")
    vehicles = detector.detect_vehicles(frame)
    print(f"[Test Inference] Vehículos detectados: {len(vehicles)}")

    for i, v in enumerate(vehicles):
        bbox = v['bbox']
        print(f"  Vehículo {i}: Clase={v['class_name']}, Confianza={v['confidence']:.2f}, Box={bbox}")
        
        # Crop vehículo
        vx1, vy1, vx2, vy2 = bbox
        vehicle_crop = frame[vy1:vy2, vx1:vx2]
        
        # 4. Detectar patente
        print("[Test Inference] Detectando patente en el vehículo...")
        plate_crop, p_bbox = detector.detect_plate(vehicle_crop)
        
        if plate_crop is not None:
            print(f"  Patente detectada! Box relativo={p_bbox}")
            
            # 5. Ejecutar OCR
            print("[Test Inference] Ejecutando OCR sobre la patente...")
            corrected, raw, conf = ocr.read_plate(plate_crop)
            print(f"  Resultado OCR:")
            print(f"    Texto corregido (Argentina): '{corrected}'")
            print(f"    Texto raw: '{raw}'")
            print(f"    Confianza: {conf:.2f}")
            print(f"    Formato Válido?: {ocr.validate_plate(corrected)}")
        else:
            print("  No se detectó ninguna patente en el vehículo.")

if __name__ == "__main__":
    main()
