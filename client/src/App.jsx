import React, { useState, useEffect, useRef } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Environment, ContactShadows, Box, Text } from '@react-three/drei';
import { Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, ArcElement } from 'chart.js';
import { Line, Doughnut } from 'react-chartjs-2';
import Avatar from './components/Avatar';
import './index.css';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, ArcElement);

function App() {
  const [payload, setPayload] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const [aiInsight, setAiInsight] = useState(null);
  const [isAiLoading, setIsAiLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [history, setHistory] = useState([]);
  const [logs, setLogs] = useState([]);
  const [showLogs, setShowLogs] = useState(false);
  const [showCamera, setShowCamera] = useState(false);
  const [showAnalytics, setShowAnalytics] = useState(false);
  const [analyticsData, setAnalyticsData] = useState(null);
  const [jobType, setJobType] = useState("Genel İSG");
  const wsRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    const connect = () => {
      const ws = new WebSocket("ws://localhost:8000/ws");
      wsRef.current = ws;
      
      ws.onopen = () => setIsConnected(true);
      
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "stream") {
          setPayload(msg.data);
          
          if (msg.data.people && msg.data.people.length > 0) {
            const p = msg.data.people[0]; // Şimdilik 1. kişi için grafik çizelim
            setHistory(prev => {
              const now = new Date();
              const timeStr = `${now.getHours()}:${now.getMinutes()}:${now.getSeconds()}`;
              // Bel eğimini grafiğe yansıt
              const newHist = [...prev, { time: timeStr, value: p.joint_angles.bel_egimi }];
              if (newHist.length > 15) newHist.shift(); // Son 15 veri
              return newHist;
            });
          }
          
        } else if (msg.type === "ai_insight") {
          setAiInsight(msg.data);
          setIsAiLoading(false);
        }
      };
      
      ws.onclose = () => {
        setIsConnected(false);
        // Otomatik yeniden bağlanma
        setTimeout(connect, 3000);
      };
    };
    
    connect();

    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  const requestAiAnalysis = () => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      setIsAiLoading(true);
      wsRef.current.send(JSON.stringify({ action: "analyze_ai", job_type: jobType }));
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    setIsUploading(true);
    try {
      const res = await fetch("http://localhost:8000/upload_video", {
        method: "POST",
        body: formData,
      });
      if (res.ok) alert("Video başarıyla yüklendi! Lütfen bekleyin...");
    } catch (err) {
      alert("Yükleme hatası!");
    }
    setIsUploading(false);
    // Reset input
    e.target.value = null;
  };

  const switchToCamera = async () => {
    try {
      await fetch("http://localhost:8000/use_camera", { method: "POST" });
      alert("Kameraya dönüldü!");
    } catch (err) {
      alert("Hata oluştu!");
    }
  };

  const stopCamera = async () => {
    try {
      await fetch("http://localhost:8000/stop_camera", { method: "POST" });
      alert("Kamera kapatıldı!");
      setPayload(null);
    } catch (err) {
      alert("Hata oluştu!");
    }
  };

  const fetchLogs = async () => {
    try {
      const res = await fetch("http://localhost:8000/api/logs");
      const data = await res.json();
      setLogs(data.logs || []);
      setShowLogs(true);
    } catch (err) {
      alert("Loglar alınırken hata oluştu!");
    }
  };

  const exportToCSV = () => {
    if (logs.length === 0) {
      alert("Dışa aktarılacak veri yok!");
      return;
    }
    
    let csvContent = "data:text/csv;charset=utf-8,";
    // BOM for UTF-8 Excel support
    csvContent = "data:text/csv;charset=utf-8,%EF%BB%BF";
    csvContent += "Tarih,Saat,Kisi ID,Risk Seviyesi,Sirt (OWAS),Kol (OWAS),Bacak (OWAS)\n";
    
    logs.forEach(log => {
      const date = new Date(log.timestamp);
      const owas = JSON.parse(log.owas_data);
      const row = `${date.toLocaleDateString()},${date.toLocaleTimeString()},${log.person_id},${log.risk_level},${owas.sirt},${owas.kollar},${owas.bacaklar}`;
      csvContent += row + "\n";
    });
    
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `ISG_Risk_Loglari_${new Date().toISOString().split('T')[0]}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="app-container">
      {/* UI Katmanı */}
      <div className="ui-layer">
        <header className="header">
          <h1>İnsan Dijital İkizi <span>ISG Risk Analizi</span></h1>
          <div className="header-controls">
            <button className="nav-btn" onClick={() => fileInputRef.current.click()} disabled={isUploading}>
              {isUploading ? "Yükleniyor..." : "📁 Video Yükle"}
            </button>
            <input 
              type="file" 
              accept="video/*" 
              ref={fileInputRef} 
              style={{ display: 'none' }} 
              onChange={handleFileUpload}
            />
            <button className="nav-btn" onClick={switchToCamera}>
              📷 Kameraya Dön
            </button>
            <button className="nav-btn" onClick={stopCamera}>
              🛑 Kamerayı Kapat
            </button>
            <button className="nav-btn" onClick={() => setShowCamera(!showCamera)}>
              {showCamera ? '👁️ Kamerayı Gizle' : '🎥 YOLO Kamerası'}
            </button>
            <button className="nav-btn log-btn" onClick={fetchLogs}>
              📜 Geçmiş Loglar
            </button>
            <button className="nav-btn" onClick={async () => {
              const res = await fetch("http://localhost:8000/api/analytics");
              const data = await res.json();
              setAnalyticsData(data);
              setShowAnalytics(true);
            }} style={{background: '#8b5cf6', borderColor: '#7c3aed', color: 'white'}}>
              📊 Yönetim Paneli
            </button>
            <div className={`status ${isConnected ? 'online' : 'offline'}`}>
              <span className="dot"></span>
              {isConnected ? 'Sistem Aktif (30 FPS)' : 'Bağlantı Bekleniyor...'}
            </div>
          </div>
        </header>

        {payload && payload.people && payload.people_count > 0 && (
          <div className="dashboard">
            <div className="stat-card">
              <h3>Kamera Ortamı</h3>
              <p className="value">{payload.people_count} Kişi Tespit Edildi</p>
            </div>
            
            {payload.people.map(p => (
              <div key={p.person_id} className="person-card">
                <h3>Kişi #{p.person_id + 1} Profil</h3>
                
                <div className="angles-grid">
                  <div className="angle-item">
                    <span>Bel Eğimi</span>
                    <strong>{p.joint_angles.bel_egimi}°</strong>
                  </div>
                  <div className="angle-item">
                    <span>Sol Omuz</span>
                    <strong>{p.joint_angles.omuz_acisi_sol}°</strong>
                  </div>
                  <div className="angle-item">
                    <span>Sağ Omuz</span>
                    <strong>{p.joint_angles.omuz_acisi_sag}°</strong>
                  </div>
                  <div className="angle-item">
                    <span>Diz (Min)</span>
                    <strong>{Math.min(p.joint_angles.diz_acisi_sol, p.joint_angles.diz_acisi_sag)}°</strong>
                  </div>
                </div>

                <div className="owas-score">
                  Sırt: {p.owas_inputs.sirt} | Kol: {p.owas_inputs.kollar} | Bacak: {p.owas_inputs.bacaklar}
                </div>

                <div className={`risk-badge ${
                  p.risk.includes('Tehlikeli') ? 'danger' : 
                  p.risk.includes('Dikkat') ? 'warning' : 'safe'
                }`}>
                  {p.risk}
                </div>
                
                <div style={{ marginTop: '1rem' }}>
                  <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>İş Tipi (AI Kapsamı):</label>
                  <select 
                    value={jobType} 
                    onChange={e => setJobType(e.target.value)}
                    style={{ width: '100%', padding: '0.5rem', marginTop: '0.3rem', borderRadius: '6px', background: 'rgba(0,0,0,0.3)', color: 'white', border: '1px solid var(--card-border)' }}
                  >
                    <option value="Genel İSG">Genel İSG</option>
                    <option value="Ağır Yük Kaldırma / Depo">Ağır Yük Kaldırma / Depo</option>
                    <option value="Montaj Hattı Çalışanı">Montaj Hattı Çalışanı</option>
                    <option value="Kaynak / Ağır Sanayi">Kaynak / Ağır Sanayi</option>
                    <option value="Ofis Masa Başı">Ofis Masa Başı</option>
                  </select>
                </div>

                <button 
                  className="ai-btn" 
                  onClick={requestAiAnalysis} 
                  disabled={isAiLoading || p.risk.includes('Güvenli')}
                >
                  {isAiLoading ? 'Yapay Zeka Analiz Ediyor...' : 'AI Çözüm Raporu İste'}
                </button>
              </div>
            ))}
            
            {/* Canlı Grafik */}
            <div className="stat-card chart-card">
              <h3>Canlı Bel Eğimi Grafiği</h3>
              <div style={{ height: '150px' }}>
                <Line 
                  data={{
                    labels: history.map(h => h.time),
                    datasets: [{
                      label: 'Bel Eğimi (°)',
                      data: history.map(h => h.value),
                      borderColor: 'rgba(59, 130, 246, 1)',
                      backgroundColor: 'rgba(59, 130, 246, 0.2)',
                      borderWidth: 2,
                      pointRadius: 2,
                      tension: 0.3
                    }]
                  }}
                  options={{
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                      y: { 
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.1)' },
                        ticks: { color: '#94a3b8' }
                      },
                      x: { 
                        grid: { display: false },
                        ticks: { color: '#94a3b8', maxTicksLimit: 5 }
                      }
                    },
                    plugins: {
                      legend: { display: false }
                    }
                  }}
                />
              </div>
            </div>
          </div>
        )}

        {aiInsight && (
          <div className="ai-modal">
            <div className="ai-content">
              <h2>🤖 İSG AI Uzman Raporu</h2>
              <button className="close-btn" onClick={() => setAiInsight(null)}>Kapat</button>
              
              <div className="ai-section">
                <h4>Sorunlu Eklem</h4>
                <p>{aiInsight.sorunlu_eklem}</p>
              </div>
              <div className="ai-section">
                <h4>Risk Analizi</h4>
                <p>{aiInsight.sorun_aciklamasi}</p>
              </div>
              <div className="ai-section">
                <h4>Çözüm Önerileri</h4>
                <ul>
                  <li><b>Mühendislik:</b> {aiInsight.cozum?.muhendislik}</li>
                  <li><b>Yönetimsel:</b> {aiInsight.cozum?.yonetimsel}</li>
                  <li><b>Kişisel:</b> {aiInsight.cozum?.kisisel}</li>
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* Geçmiş Loglar Modalı */}
        {showLogs && (
          <div className="logs-modal">
            <div className="logs-content">
              <div className="logs-header">
                <h2>📜 Geçmiş İSG Logları</h2>
                <div style={{display: 'flex', gap: '1rem'}}>
                  <button className="nav-btn" onClick={exportToCSV} style={{background: '#10b981', borderColor: '#059669'}}>📥 CSV İndir</button>
                  <button className="close-btn" onClick={() => setShowLogs(false)}>Kapat</button>
                </div>
              </div>
              <div className="logs-table-container">
                <table className="logs-table">
                  <thead>
                    <tr>
                      <th>Zaman</th>
                      <th>Kişi ID</th>
                      <th>Risk Durumu</th>
                      <th>Sırt</th>
                      <th>Kol</th>
                      <th>Bacak</th>
                    </tr>
                  </thead>
                  <tbody>
                    {logs.length > 0 ? logs.map((log, idx) => (
                      <tr key={idx}>
                        <td>{new Date(log.timestamp).toLocaleTimeString()}</td>
                        <td>#{log.person_id}</td>
                        <td>
                          <span className={`badge ${
                            log.risk_level.includes('Tehlikeli') ? 'danger' : 
                            log.risk_level.includes('Dikkat') ? 'warning' : 'safe'
                          }`}>
                            {log.risk_level}
                          </span>
                        </td>
                        <td>{JSON.parse(log.owas_data).sirt}</td>
                        <td>{JSON.parse(log.owas_data).kollar}</td>
                        <td>{JSON.parse(log.owas_data).bacaklar}</td>
                      </tr>
                    )) : (
                      <tr><td colSpan="6" style={{textAlign: 'center', padding: '1rem'}}>Veri bulunamadı.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* YOLO Kamera Paneli (Ekranın sağ alt köşesinde) */}
        {showCamera && (
          <div style={{
            position: 'absolute',
            bottom: '2rem',
            right: '2rem',
            width: '320px',
            background: 'var(--card-bg)',
            border: '1px solid var(--card-border)',
            borderRadius: '12px',
            overflow: 'hidden',
            boxShadow: '0 10px 30px rgba(0,0,0,0.5)',
            zIndex: 50
          }}>
            <div style={{ padding: '0.5rem 1rem', background: 'rgba(0,0,0,0.4)', fontSize: '0.8rem', fontWeight: 'bold', display: 'flex', justifyContent: 'space-between' }}>
              <span>YOLOv8 + MediaPipe Canlı Akış</span>
              <span style={{ cursor: 'pointer' }} onClick={() => setShowCamera(false)}>✖</span>
            </div>
            {/* Eğer kamera kapalıysa tarayıcı kırık resim göstermesin diye src kontrolü */}
            <img 
              src={isConnected ? "http://localhost:8000/video_feed" : ""} 
              alt="YOLO Kamera Bekleniyor..."
              style={{ width: '100%', height: 'auto', display: 'block', minHeight: '180px', objectFit: 'cover' }}
            />
          </div>
        )}

        {/* Analitik ve Yönetim Paneli Modalı */}
        {showAnalytics && analyticsData && (
          <div className="logs-modal" style={{zIndex: 110}}>
            <div className="logs-content" style={{width: '800px'}}>
              <div className="logs-header">
                <h2>📊 Fabrika Yönetim Raporu</h2>
                <button className="close-btn" onClick={() => setShowAnalytics(false)}>Kapat</button>
              </div>
              <div style={{padding: '2rem', display: 'flex', gap: '2rem', flexWrap: 'wrap'}}>
                <div className="stat-card" style={{flex: '1', minWidth: '300px'}}>
                  <h3>Genel Risk Dağılımı</h3>
                  <div style={{height: '250px', display: 'flex', justifyContent: 'center', marginTop: '1rem'}}>
                    <Doughnut 
                      data={{
                        labels: ['Güvenli', 'Dikkat', 'Tehlikeli'],
                        datasets: [{
                          data: [
                            analyticsData.distribution['Güvenli'],
                            analyticsData.distribution['Dikkat'],
                            analyticsData.distribution['Tehlikeli']
                          ],
                          backgroundColor: ['rgba(34, 197, 94, 0.8)', 'rgba(245, 158, 11, 0.8)', 'rgba(239, 68, 68, 0.8)'],
                          borderColor: ['#22c55e', '#f59e0b', '#ef4444'],
                          borderWidth: 1
                        }]
                      }}
                      options={{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { position: 'bottom', labels: {color: '#f8fafc'} } },
                        cutout: '70%'
                      }}
                    />
                  </div>
                </div>
                
                <div className="stat-card" style={{flex: '1', minWidth: '300px', display: 'flex', flexDirection: 'column', gap: '1rem'}}>
                  <h3>Özet İstatistikler</h3>
                  <div style={{background: 'rgba(255,255,255,0.05)', padding: '1rem', borderRadius: '8px'}}>
                    <div style={{fontSize: '0.8rem', color: 'var(--text-muted)'}}>Toplam Kaydedilen Anomali / Duruş</div>
                    <div style={{fontSize: '2rem', fontWeight: 'bold'}}>{
                      analyticsData.distribution['Güvenli'] + analyticsData.distribution['Dikkat'] + analyticsData.distribution['Tehlikeli']
                    }</div>
                  </div>
                  <div style={{background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.3)', padding: '1rem', borderRadius: '8px'}}>
                    <div style={{fontSize: '0.8rem', color: '#ef4444'}}>Kritik Müdahale Gereken Olay Sayısı</div>
                    <div style={{fontSize: '2rem', fontWeight: 'bold', color: '#ef4444'}}>{analyticsData.distribution['Tehlikeli']}</div>
                  </div>
                  <p style={{fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: '1.5'}}>
                    Bu veriler dijital ikiz üzerinden canlı toplanan SQLite loglarından anlık olarak derlenmektedir.
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* 3D Dijital İkiz Katmanı */}
      <div className="canvas-layer">
        <Canvas camera={{ position: [0, 1.5, 5], fov: 45 }}>
          {/* Çevreyi fabrika/depo gibi hissettirmek için warehouse preset */}
          <Environment preset="warehouse" />
          <ambientLight intensity={0.6} />
          <directionalLight position={[-5, 5, 5]} intensity={1.5} castShadow />
          
          {/* Zemin / Grid (Fabrika zemini efekti) */}
          <mesh rotation={[-Math.PI/2, 0, 0]} position={[0, -1.2, 0]} receiveShadow>
            <planeGeometry args={[20, 20]} />
            <meshStandardMaterial color="#1e293b" depthWrite={false} transparent opacity={0.8} />
          </mesh>
          <gridHelper args={[20, 20, '#3b82f6', '#334155']} position={[0, -1.19, 0]} />

          {payload && payload.people && payload.people.length > 0 ? (
            payload.people.map((person) => {
               const xOffset = (person.person_id * 1.5) - ((payload.people_count - 1) * 0.75);
               return (
                 <group key={`person-${person.person_id}`} position={[xOffset, -1.2, 0]}>
                   <Avatar person={person} />
                 </group>
               );
            })
          ) : (
            <group position={[0, -1.2, 0]}>
              <Avatar person={null} />
            </group>
          )}

          {/* Fabrika Nesneleri (YOLO Sınıfları) */}
          {payload && payload.objects && payload.objects.map((obj) => {
            // Basit bir 2D -> 3D koordinat haritalaması (Yaklaşık bir pozisyon)
            // Kamera 640x480 gibi düşünürsek:
            const cx = (obj.bbox[0] + obj.bbox[2]) / 2;
            const cy = (obj.bbox[1] + obj.bbox[3]) / 2;
            const px = ((cx / 640) - 0.5) * 4; // x yayılımı
            const py = -((cy / 480) - 0.5) * 3; // y yayılımı (ters)
            
            return (
              <group key={`obj-${obj.id}`} position={[px, py, 1.5]}>
                <Box args={[0.3, 0.3, 0.3]}>
                  <meshStandardMaterial color="#fcd34d" wireframe={true} />
                </Box>
                <Text position={[0, 0.25, 0]} fontSize={0.15} color="white" anchorX="center" anchorY="middle">
                  {obj.name.toUpperCase()}
                </Text>
              </group>
            );
          })}
          
          <ContactShadows position={[0, -1.18, 0]} opacity={0.5} scale={10} blur={2.5} far={4} />
          <OrbitControls 
            makeDefault 
            minPolarAngle={Math.PI / 4} 
            maxPolarAngle={Math.PI / 1.8} 
            enableZoom={true} 
          />
        </Canvas>
      </div>
    </div>
  );
}

export default App;
