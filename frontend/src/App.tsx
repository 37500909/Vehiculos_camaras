import React, { useState, useEffect, useRef } from 'react';
import { 
  Camera, Settings, History, Edit, CheckCircle, AlertTriangle, 
  RefreshCw, MapPin, Database, Check, X, Eye,
  User, Bike, Car, Truck, ZoomIn
} from 'lucide-react';

interface Detection {
  id: number;
  timestamp: string;
  plate_text: string;
  original_plate_text: string;
  confidence: number;
  vehicle_class: string;
  vehicle_image_path: string;
  plate_image_path: string;
  verified: boolean;
}

interface AppSettings {
  camera_url: string;
  roi: number[][];
}

const BACKEND_URL = 'http://localhost:8000';
const WS_URL = 'ws://localhost:8000/ws';

interface StatsData {
  counted: {
    truck: number;
    car: number;
    bus: number;
    motorcycle: number;
    bicycle: number;
    person: number;
    total: number;
  };
  db_detections: number;
}

export default function App() {
  const [detections, setDetections] = useState<Detection[]>([]);
  const [settings, setSettings] = useState<AppSettings>({
    camera_url: '',
    roi: []
  });
  
  // Estadísticas
  const [stats, setStats] = useState<StatsData>({
    counted: { truck: 0, car: 0, bus: 0, motorcycle: 0, bicycle: 0, person: 0, total: 0 },
    db_detections: 0
  });

  // Zoom
  const [zoomLevel, setZoomLevel] = useState<number>(1);
  const [autoCenterRoi, setAutoCenterRoi] = useState<boolean>(true);
  
  // Estados UI
  const [loading, setLoading] = useState(true);
  const [cameraUrlInput, setCameraUrlInput] = useState('');
  const [roiMode, setRoiMode] = useState(false);
  const [roiPoints, setRoiPoints] = useState<[number, number][]>([]);
  const [showSettings, setShowSettings] = useState(false);
  
  // Alerta de detección nueva (animación de parpadeo)
  const [newDetectionId, setNewDetectionId] = useState<number | null>(null);

  // Modal de edición
  const [editingDetection, setEditingDetection] = useState<Detection | null>(null);
  const [editedPlate, setEditedPlate] = useState('');

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  // Cargar datos iniciales
  useEffect(() => {
    fetchDetections();
    fetchSettings();
    fetchStats();

    const interval = setInterval(fetchStats, 3000);
    return () => clearInterval(interval);
  }, []);

  // Configurar WebSocket
  useEffect(() => {
    connectWebSocket();
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const fetchStats = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/stats`);
      const data = await res.json();
      setStats(data);
    } catch (err) {
      console.error('Error cargando estadísticas:', err);
    }
  };

  const connectWebSocket = () => {
    console.log('Conectando a WebSocket...');
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === 'stats') {
        setStats((prev) => ({
          ...prev,
          counted: data.counted
        }));
      } else {
        console.log('Nueva detección recibida por WS:', data);
        // Añadir la detección al principio de la lista
        setDetections((prev) => [data, ...prev]);
        setStats((prev) => ({
          ...prev,
          db_detections: prev.db_detections + 1
        }));
        
        // Marcar id para efecto visual
        setNewDetectionId(data.id);
        setTimeout(() => setNewDetectionId(null), 5000);
      }
    };

    ws.onclose = () => {
      console.log('WebSocket cerrado. Reintentando en 5 segundos...');
      setTimeout(connectWebSocket, 5000);
    };

    ws.onerror = (err) => {
      console.error('Error de WebSocket:', err);
    };
  };

  const fetchDetections = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/detections`);
      const data = await res.json();
      setDetections(data);
    } catch (err) {
      console.error('Error cargando historial:', err);
    } finally {
      setLoading(false);
    }
  };

  const fetchSettings = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/settings`);
      const data = await res.json();
      setSettings(data);
      setCameraUrlInput(data.camera_url);
      // Mapear los puntos del ROI del backend para el editor local
      if (data.roi) {
        setRoiPoints(data.roi.map((p: number[]) => [p[0], p[1]]));
      }
    } catch (err) {
      console.error('Error cargando configuración:', err);
    }
  };

  const saveSettings = async (updatedCameraUrl?: string, updatedRoi?: number[][]) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/settings`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_url: updatedCameraUrl !== undefined ? updatedCameraUrl : settings.camera_url,
          roi: updatedRoi !== undefined ? updatedRoi : settings.roi
        })
      });
      if (res.ok) {
        fetchSettings();
        alert('Configuración guardada correctamente.');
      }
    } catch (err) {
      console.error('Error guardando configuración:', err);
      alert('Error al guardar la configuración.');
    }
  };

  const handleVerifyDetection = async (id: number, plate: string) => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/detections/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          plate_text: plate,
          verified: true
        })
      });
      if (res.ok) {
        const updated = await res.json();
        setDetections((prev) => prev.map((d) => (d.id === id ? updated : d)));
        setEditingDetection(null);
      }
    } catch (err) {
      console.error('Error verificando:', err);
    }
  };

  const getRoiCentroid = () => {
    if (!roiPoints || roiPoints.length === 0) return { x: 0.5, y: 0.5 };
    const sumX = roiPoints.reduce((sum, p) => sum + p[0], 0);
    const sumY = roiPoints.reduce((sum, p) => sum + p[1], 0);
    return {
      x: sumX / roiPoints.length,
      y: sumY / roiPoints.length
    };
  };

  const getVehicleClassSpanish = (cls: string) => {
    switch (cls.toLowerCase()) {
      case 'truck': return 'Camión';
      case 'car': return 'Auto/Camioneta';
      case 'bus': return 'Colectivo';
      case 'motorcycle': return 'Moto';
      case 'bicycle': return 'Bicicleta';
      case 'person': return 'Peatón';
      default: return cls;
    }
  };

  // Dibujar ROI en el canvas interactivo
  useEffect(() => {
    if (roiMode && canvasRef.current) {
      drawCanvas();
    }
  }, [roiMode, roiPoints]);

  const drawCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Dibujar líneas entre puntos
    if (roiPoints.length > 0) {
      ctx.strokeStyle = '#06B6D4';
      ctx.lineWidth = 3;
      ctx.fillStyle = 'rgba(6, 182, 212, 0.2)';
      ctx.beginPath();
      
      roiPoints.forEach(([x, y], idx) => {
        const px = x * canvas.width;
        const py = y * canvas.height;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);

        // Dibujar nodo
        ctx.fillStyle = '#FFF';
        ctx.beginPath();
        ctx.arc(px, py, 6, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = '#06B6D4';
        ctx.stroke();
      });

      if (roiPoints.length === 4) {
        ctx.closePath();
        ctx.fillStyle = 'rgba(6, 182, 212, 0.2)';
        ctx.fill();
        ctx.stroke();
      }
    }
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!roiMode) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) / canvas.width;
    const y = (e.clientY - rect.top) / canvas.height;

    if (roiPoints.length >= 4) {
      // Reiniciar puntos
      setRoiPoints([[x, y]]);
    } else {
      setRoiPoints((prev) => [...prev, [x, y]]);
    }
  };

  const saveRoiSettings = () => {
    if (roiPoints.length !== 4) {
      alert('Debes definir exactamente 4 puntos para el polígono de la balanza.');
      return;
    }
    saveSettings(settings.camera_url, roiPoints);
    setRoiMode(false);
  };

  return (
    <div className="app-container">
      {/* Header */}
      <header className="header">
        <div className="header-title">
          <Camera size={28} className="text-cyan-400" />
          <span>Control ANPR Balanza - Argentina</span>
        </div>
        <div className="flex items-center gap-4">
          <div className="header-status">
            <span className="inline-block w-2.5 h-2.5 bg-emerald-500 rounded-full animate-ping mr-1"></span>
            Sistema Activo
          </div>
          <button 
            className="btn btn-secondary"
            onClick={() => setShowSettings(!showSettings)}
            style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}
          >
            <Settings size={18} />
            {showSettings ? 'Ocultar Panel' : 'Ajustes'}
          </button>
        </div>
      </header>

      {/* Stats Dashboard */}
      <section className="stats-dashboard">
        <div className="stats-grid">
          {/* Card: Total */}
          <div className="stat-card">
            <div className="stat-icon-wrapper cyan">
              <Camera size={20} />
            </div>
            <div className="stat-info">
              <span className="stat-value">{stats.counted.total}</span>
              <span className="stat-label">Total Avistados</span>
            </div>
          </div>
          {/* Card: Camiones */}
          <div className="stat-card">
            <div className="stat-icon-wrapper orange">
              <Truck size={20} />
            </div>
            <div className="stat-info">
              <span className="stat-value">{stats.counted.truck}</span>
              <span className="stat-label">Camiones</span>
            </div>
          </div>
          {/* Card: Autos/Camionetas */}
          <div className="stat-card">
            <div className="stat-icon-wrapper blue">
              <Car size={20} />
            </div>
            <div className="stat-info">
              <span className="stat-value">{stats.counted.car}</span>
              <span className="stat-label">Autos/Camionetas</span>
            </div>
          </div>
          {/* Card: Motos y Bicis */}
          <div className="stat-card">
            <div className="stat-icon-wrapper green">
              <Bike size={20} />
            </div>
            <div className="stat-info">
              <span className="stat-value">{stats.counted.motorcycle + stats.counted.bicycle}</span>
              <span className="stat-label">Motos/Bicicletas</span>
            </div>
          </div>
          {/* Card: Peatones */}
          <div className="stat-card">
            <div className="stat-icon-wrapper red">
              <User size={20} />
            </div>
            <div className="stat-info">
              <span className="stat-value">{stats.counted.person || 0}</span>
              <span className="stat-label">Peatones</span>
            </div>
          </div>
          {/* Card: Patentes */}
          <div className="stat-card">
            <div className="stat-icon-wrapper cyan">
              <Database size={20} />
            </div>
            <div className="stat-info">
              <span className="stat-value">{stats.db_detections}</span>
              <span className="stat-label">Patentes Registradas</span>
            </div>
          </div>
        </div>
      </section>

      {/* Main Layout */}
      <main className="main-content">
        {/* Left Side - Video Feed & Settings */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          
          {/* Live Stream Panel */}
          <div className="glass-panel">
            <h2 style={{ fontSize: '1.2rem', fontWeight: 600, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Eye size={20} className="text-cyan-400" />
              Feed de Cámara en Vivo
            </h2>
            
            <div className="video-wrapper">
              <img 
                src={`${BACKEND_URL}/api/video_feed?t=${Date.now()}`} 
                alt="Stream en vivo"
                className="video-stream"
                style={{
                  transform: `scale(${zoomLevel})`,
                  transformOrigin: (zoomLevel > 1 && autoCenterRoi)
                    ? `${getRoiCentroid().x * 100}% ${getRoiCentroid().y * 100}%`
                    : 'center center',
                  transition: 'transform 0.3s ease, transform-origin 0.3s ease'
                }}
              />
              <div className="video-overlay">
                <div className="scan-line"></div>
              </div>

              {/* Canvas para dibujar el ROI */}
              {roiMode && (
                <canvas
                  ref={canvasRef}
                  width={1280}
                  height={720}
                  onClick={handleCanvasClick}
                  className="roi-canvas"
                />
              )}
            </div>

            {/* Acciones de ROI */}
            <div style={{ display: 'flex', gap: '1rem', marginTop: '1rem' }}>
              {!roiMode ? (
                <button className="btn btn-primary" onClick={() => setRoiMode(true)}>
                  <MapPin size={18} /> Configurar Área Balanza (ROI)
                </button>
              ) : (
                <>
                  <button className="btn btn-primary" onClick={saveRoiSettings}>
                    <Check size={18} /> Guardar Área
                  </button>
                  <button 
                    className="btn btn-secondary" 
                    onClick={() => {
                      setRoiMode(false);
                      // Restaurar original
                      setRoiPoints(settings.roi.map((p) => [p[0], p[1]]));
                    }}
                  >
                    <X size={18} /> Cancelar
                  </button>
                  <span style={{ alignSelf: 'center', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                    Haz click en 4 puntos sobre el video para definir las esquinas de la balanza.
                  </span>
                </>
              )}
            </div>

            {/* Control de Zoom Digital */}
            {!roiMode && (
              <div className="zoom-control-bar">
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <ZoomIn size={16} className="text-cyan-400" />
                  <span style={{ fontSize: '0.85rem', fontWeight: 500, color: 'var(--text-primary)' }}>Zoom Digital:</span>
                </div>
                <div className="zoom-btn-group">
                  {[1, 1.5, 2, 3].map((level) => (
                    <button
                      key={level}
                      onClick={() => setZoomLevel(level)}
                      className={`zoom-btn ${zoomLevel === level ? 'active' : ''}`}
                    >
                      {level}x
                    </button>
                  ))}
                </div>
                {roiPoints.length === 4 && (
                  <label className="zoom-checkbox-label">
                    <input
                      type="checkbox"
                      checked={autoCenterRoi}
                      onChange={(e) => setAutoCenterRoi(e.target.checked)}
                      style={{ cursor: 'pointer' }}
                    />
                    <span>Auto-centrar en Balanza</span>
                  </label>
                )}
              </div>
            )}
          </div>

          {/* Settings Sub-Panel */}
          {showSettings && (
            <div className="glass-panel">
              <h3 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Settings size={18} />
                Ajustes Avanzados
              </h3>
              <div className="settings-section">
                <div className="form-group">
                  <label className="form-label">Canal / URL de Cámara (RTSP o Video de Prueba)</label>
                  <input 
                    type="text" 
                    value={cameraUrlInput}
                    onChange={(e) => setCameraUrlInput(e.target.value)}
                    className="form-input"
                    placeholder="mock_video.mp4 o rtsp://usuario:clave@ip:puerto/h264"
                  />
                </div>
                <button 
                  className="btn btn-primary" 
                  onClick={() => saveSettings(cameraUrlInput, settings.roi)}
                  style={{ alignSelf: 'flex-start' }}
                >
                  <RefreshCw size={16} /> Aplicar Cambios
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Right Side - Detections Log */}
        <div className="glass-panel">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1.5rem' }}>
            <h2 style={{ fontSize: '1.2rem', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <History size={20} className="text-cyan-400" />
              Lecturas de Patentes
            </h2>
            <button className="btn btn-secondary" onClick={fetchDetections} style={{ padding: '0.4rem 0.8rem' }}>
              <RefreshCw size={16} />
            </button>
          </div>

          {loading ? (
            <div style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: '3rem' }}>
              Cargando historial...
            </div>
          ) : detections.length === 0 ? (
            <div style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '5rem' }}>
              Esperando lecturas de la balanza...
            </div>
          ) : (
            <div className="detection-list">
              {detections.map((d) => {
                const isMercosur = d.plate_text.length === 7;
                const dateObj = new Date(d.timestamp);
                const timeStr = dateObj.toLocaleTimeString();
                const dateStr = dateObj.toLocaleDateString();
                const isNew = d.id === newDetectionId;

                return (
                  <div key={d.id} className={`detection-card ${isNew ? 'new-alert' : ''}`}>
                    {/* Foto del camión */}
                    <div className="vehicle-img-box">
                      <img 
                        src={`${BACKEND_URL}/storage/${d.vehicle_image_path}`} 
                        alt="Vehículo" 
                        className="vehicle-img"
                      />
                    </div>

                    {/* Información de lectura */}
                    <div className="detection-info">
                      <div className="plate-text">
                        <span>{d.plate_text}</span>
                        <span className="plate-badge">{isMercosur ? 'ARG MERCOSUR' : 'ARG REGULAR'}</span>
                        <span className="plate-badge" style={{ backgroundColor: 'var(--bg-tertiary)', border: '1px solid var(--border-color)', color: 'var(--text-secondary)' }}>
                          {getVehicleClassSpanish(d.vehicle_class)}
                        </span>
                      </div>
                      
                      {/* Recorte de la patente */}
                      <div className="plate-crop-box" style={{ marginTop: '0.25rem', marginBottom: '0.25rem' }}>
                        <img 
                          src={`${BACKEND_URL}/storage/${d.plate_image_path}`} 
                          alt="Recorte de Patente"
                          className="plate-crop-img"
                        />
                      </div>

                      <div className="detection-meta">
                        <span>{dateStr} {timeStr}</span>
                        <span>•</span>
                        <span>Conf: {(d.confidence * 100).toFixed(0)}%</span>
                      </div>
                    </div>

                    {/* Acciones */}
                    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '0.5rem' }}>
                      {d.verified ? (
                        <span className="verified-badge">
                          <CheckCircle size={14} /> Verificado
                        </span>
                      ) : (
                        <span className="unverified-badge">
                          <AlertTriangle size={14} /> Por Verificar
                        </span>
                      )}
                      
                      <button 
                        className="btn btn-secondary"
                        onClick={() => {
                          setEditingDetection(d);
                          setEditedPlate(d.plate_text);
                        }}
                        style={{ padding: '0.35rem 0.6rem', fontSize: '0.8rem' }}
                      >
                        <Edit size={14} /> Editar
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </main>

      {/* Modal de Edición / Verificación */}
      {editingDetection && (
        <div className="modal-overlay">
          <div className="modal-content">
            <div className="modal-header">
              <h3 className="modal-title">Editar Patente Detectada</h3>
              <button className="modal-close" onClick={() => setEditingDetection(null)}>
                <X size={20} />
              </button>
            </div>
            <div className="modal-body">
              <div style={{ display: 'flex', gap: '1rem', background: 'var(--bg-primary)', padding: '1rem', borderRadius: '8px' }}>
                <div style={{ flex: 1 }}>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Foto Patente Recortada:</span>
                  <div className="plate-crop-box" style={{ width: '100%', height: '50px', marginTop: '0.5rem', background: '#FFF' }}>
                    <img 
                      src={`${BACKEND_URL}/storage/${editingDetection.plate_image_path}`} 
                      alt="Recorte de Patente"
                      className="plate-crop-img"
                    />
                  </div>
                </div>
                <div style={{ flex: 1 }}>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Foto Camión:</span>
                  <div className="vehicle-img-box" style={{ width: '100%', height: '50px', marginTop: '0.5rem' }}>
                    <img 
                      src={`${BACKEND_URL}/storage/${editingDetection.vehicle_image_path}`} 
                      alt="Vehículo" 
                      className="vehicle-img"
                    />
                  </div>
                </div>
              </div>

              <div className="form-group">
                <label className="form-label">Texto de la Patente</label>
                <input 
                  type="text" 
                  value={editedPlate}
                  onChange={(e) => setEditedPlate(e.target.value.toUpperCase())}
                  className="form-input"
                  style={{ fontSize: '1.4rem', fontFamily: 'monospace', letterSpacing: '2px', textAlign: 'center' }}
                />
              </div>

              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                <span>Lectura Original del OCR: <strong>{editingDetection.original_plate_text}</strong> (Confianza: {(editingDetection.confidence * 100).toFixed(0)}%)</span>
              </div>
            </div>
            
            <div className="modal-footer">
              <button className="btn btn-secondary" onClick={() => setEditingDetection(null)}>
                Cancelar
              </button>
              <button 
                className="btn btn-primary" 
                onClick={() => handleVerifyDetection(editingDetection.id, editedPlate)}
              >
                <Check size={18} /> Confirmar y Verificar
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
