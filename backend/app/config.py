import os
from pathlib import Path

# Paths principales
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = BASE_DIR / "app" / "anpr.db"

# Crear directorios si no existen
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(STORAGE_DIR / "vehicles", exist_ok=True)
os.makedirs(STORAGE_DIR / "plates", exist_ok=True)

# Configuración de Inferencia
YOLO_VEHICLE_MODEL = "yolov8n.pt"  # Se descarga automáticamente de Ultralytics
YOLO_PLATE_MODEL = "yolov8n.pt"    # Usaremos el modelo general o uno específico de patentes. Para inicio, detectamos con YOLO general y OCR.
VEHICLE_CONF_THRESHOLD = 0.5
PLATE_CONF_THRESHOLD = 0.4

# Umbral de coincidencia de OCR
OCR_CONF_THRESHOLD = 0.35

# Expresiones regulares para patentes argentinas
# Formato Tradicional: AAA 123 (3 letras, 3 números)
# Formato Mercosur: AA 123 BB (2 letras, 3 números, 2 letras)
ARGENTINA_PLATE_REGEXES = [
    r"^[A-Z]{3}\d{3}$",        # Tradicional
    r"^[A-Z]{2}\d{3}[A-Z]{2}$"  # Mercosur
]

# Configuración de Cámara / Video
# Si se provee una URL RTSP, se conectará a la cámara. Si no, usará un video simulado de pruebas.
CAMERA_URL = os.getenv("CAMERA_URL", "https://mistserver.telpin.com.ar:8443/hls/fuente/index.m3u8")

# Región de Interés (ROI) inicial en la balanza.
# Son coordenadas normalizadas (x, y) de 0.0 a 1.0 que forman el polígono.
# El usuario podrá editar esto desde el frontend.
DEFAULT_ROI = [
    [0.1, 0.3],  # Superior izquierdo
    [0.9, 0.3],  # Superior derecho
    [0.9, 0.9],  # Inferior derecho
    [0.1, 0.9]   # Inferior izquierdo
]
