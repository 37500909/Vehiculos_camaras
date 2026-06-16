import uvicorn
import os
import sys

# Agregar el directorio actual al path de Python para evitar errores de importación
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    print("[ANPR System] Iniciando servidor FastAPI en http://localhost:8000")
    print("[ANPR System] Documentación Swagger disponible en http://localhost:8000/docs")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
