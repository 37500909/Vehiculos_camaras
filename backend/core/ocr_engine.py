import re
import easyocr
import torch
import numpy as np
import cv2

class OCREngine:
    def __init__(self):
        # Verificar disponibilidad de GPU
        self.use_gpu = torch.cuda.is_available()
        print(f"[OCR Engine] Iniciando EasyOCR. GPU habilitada: {self.use_gpu}")
        # Inicializar lector para idioma español/inglés
        self.reader = easyocr.Reader(['es', 'en'], gpu=self.use_gpu)

        # Tablas de corrección de caracteres confusos
        self.to_letters = {
            '0': 'O', '1': 'I', '2': 'Z', '3': 'B', '4': 'A', '5': 'S', '6': 'G', '8': 'B'
        }
        self.to_digits = {
            'O': '0', 'I': '1', 'J': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6', 'T': '7', 'A': '4'
        }

    def clean_text(self, text: str) -> str:
        """Limpia el texto dejando solo caracteres alfanuméricos en mayúsculas."""
        if not text:
            return ""
        # Convertir a mayúsculas y remover caracteres no alfanuméricos
        text = text.upper().strip()
        text = re.sub(r'[^A-Z0-9]', '', text)
        return text

    def correct_plate_format(self, text: str) -> str:
        """
        Aplica correcciones específicas para patentes de Argentina:
        - Tradicional: AAA 123 (6 caracteres) -> LLL NNN
        - Mercosur: AA 123 BB (7 caracteres) -> LL NNN LL
        """
        cleaned = self.clean_text(text)
        length = len(cleaned)

        if length == 6:
            # Formato AAA 123 (LLL NNN)
            corrected = []
            for i, char in enumerate(cleaned):
                if i < 3:  # Deberían ser letras
                    corrected.append(self.to_letters.get(char, char))
                else:  # Deberían ser números
                    corrected.append(self.to_digits.get(char, char))
            return "".join(corrected)

        elif length == 7:
            # Formato AA 123 BB (LL NNN LL)
            corrected = []
            for i, char in enumerate(cleaned):
                if i in [0, 1, 5, 6]:  # Deberían ser letras
                    corrected.append(self.to_letters.get(char, char))
                else:  # Deberían ser números
                    corrected.append(self.to_digits.get(char, char))
            return "".join(corrected)

        return cleaned

    def validate_plate(self, text: str) -> bool:
        """Verifica si la patente sigue alguno de los formatos válidos de Argentina."""
        # Formato Tradicional: 3 letras y 3 números (AAA123)
        tradicional_pattern = r"^[A-Z]{3}\d{3}$"
        # Formato Mercosur: 2 letras, 3 números y 2 letras (AA123BB)
        mercosur_pattern = r"^[A-Z]{2}\d{3}[A-Z]{2}$"

        if re.match(tradicional_pattern, text) or re.match(mercosur_pattern, text):
            return True
        return False

    def read_plate(self, image_np: np.ndarray):
        """
        Realiza el OCR sobre la imagen recortada de la patente.
        Retorna: (patente_corregida, patente_original, confianza)
        """
        try:
            # Mejorar contraste para optimizar OCR
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
            # Redimensionar si es muy pequeña para mejorar legibilidad
            h, w = gray.shape[:2]
            if w < 150:
                gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            results = self.reader.readtext(gray)
            
            if not results:
                return None, None, 0.0

            # Agrupar lecturas si el OCR detecta fragmentos
            raw_text = ""
            total_conf = 0.0
            count = 0
            
            # Ordenar lecturas de izquierda a derecha
            results = sorted(results, key=lambda x: x[0][0][0])

            for bbox, text, conf in results:
                raw_text += text
                total_conf += conf
                count += 1

            original_text = self.clean_text(raw_text)
            corrected_text = self.correct_plate_format(original_text)
            avg_conf = (total_conf / count) if count > 0 else 0.0

            return corrected_text, original_text, avg_conf

        except Exception as e:
            print(f"[OCR Engine Error] Error procesando OCR: {str(e)}")
            return None, None, 0.0
