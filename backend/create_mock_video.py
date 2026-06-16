import cv2
import numpy as np

def create_mock_video():
    # Cargar la imagen del camión
    truck_img = cv2.imread("truck_with_plate.png")
    if truck_img is None:
        print("Error: No se encontró truck_with_plate.png")
        return

    # Redimensionar el camión para que quepa en nuestro lienzo de video
    # Usaremos una escala cómoda (ej. 600x600)
    truck_img = cv2.resize(truck_img, (600, 600))
    th, tw = truck_img.shape[:2]

    # Configuración del video de salida
    width, height = 1280, 720
    fps = 30
    duration_frames = 240  # 8 segundos a 30 FPS
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter("mock_video.mp4", fourcc, fps, (width, height))

    print("[MockVideo] Generando mock_video.mp4...")

    for frame_idx in range(duration_frames):
        # Crear un fondo gris (simulando asfalto/balanza)
        frame = np.ones((height, width, 3), dtype=np.uint8) * 80
        
        # Dibujar líneas amarillas y blancas de la calle/balanza para realismo
        cv2.line(frame, (0, 200), (width, 200), (255, 255, 255), 2)
        cv2.line(frame, (0, 520), (width, 520), (255, 255, 255), 2)
        # Plataforma de la balanza (rectángulo central azul grisáceo)
        cv2.rectangle(frame, (340, 220), (940, 500), (120, 130, 140), -1)
        cv2.rectangle(frame, (340, 220), (940, 500), (200, 200, 200), 3)

        # Calcular posición del camión (x, y) según el frame
        if frame_idx < 60:
            # Ingresando: de izquierda a centro
            progress = frame_idx / 60.0
            x = int(-tw + (width // 2 - tw // 2 + tw) * progress)
            y = int(height // 2 - th // 2)
        elif frame_idx < 180:
            # Detenido en la balanza (frame 60 al 180 = 4 segundos)
            x = width // 2 - tw // 2
            y = height // 2 - th // 2
        else:
            # Saliendo: del centro hacia la derecha
            progress = (frame_idx - 180) / 60.0
            x = int((width // 2 - tw // 2) + (width - (width // 2 - tw // 2)) * progress)
            y = int(height // 2 - th // 2)

        # Superponer la imagen del camión en las coordenadas x, y
        # Asegurando límites del lienzo
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + tw), min(height, y + th)

        tx1 = x1 - x
        ty1 = y1 - y
        tx2 = tx1 + (x2 - x1)
        ty2 = ty1 + (y2 - y1)

        if x2 > x1 and y2 > y1:
            frame[y1:y2, x1:x2] = truck_img[ty1:ty2, tx1:tx2]

        # Añadir texto en el video con información técnica simulada
        cv2.putText(frame, f"CAMARA 01 - BALANZA DE INGRESO", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"FRAME: {frame_idx}/{duration_frames} - FPS: {fps}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        out.write(frame)

    out.release()
    print("[MockVideo] mock_video.mp4 generado con éxito!")

if __name__ == "__main__":
    create_mock_video()
