from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, func
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime

DATABASE_URL = "sqlite:///./isg_risk.db"

# Multi-thread ortamda (FastAPI + Background loop) çalışacağı için check_same_thread=False
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class RiskLog(Base):
    __tablename__ = "risk_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    person_id = Column(Integer, index=True)
    risk_level = Column(String)
    
    # OWAS Skorları
    sirt_skoru = Column(Integer)
    kol_skoru = Column(Integer)
    bacak_skoru = Column(Integer)
    
    # Kritik Açılar
    bel_egimi = Column(Float)
    sol_omuz = Column(Float)
    sag_omuz = Column(Float)

# Tabloları veritabanında oluştur
Base.metadata.create_all(bind=engine)

def log_risk(person_id, risk_level, owas, angles):
    """
    Riski veritabanına kaydeder.
    Her saniye binlerce kayıt atmamak için server.py'de throttling (gecikme) uygulanacak.
    """
    db = SessionLocal()
    try:
        log_entry = RiskLog(
            person_id=person_id,
            risk_level=risk_level,
            sirt_skoru=owas["sirt"],
            kol_skoru=owas["kollar"],
            bacak_skoru=owas["bacaklar"],
            bel_egimi=angles.get("bel_egimi", 0),
            sol_omuz=angles.get("omuz_acisi_sol", 0),
            sag_omuz=angles.get("omuz_acisi_sag", 0)
        )
        db.add(log_entry)
        db.commit()
    except Exception as e:
        print("[DB HATA] Veritabanı kaydı başarısız:", e)
    finally:
        db.close()

def get_recent_logs(limit=50):
    """API üzerinden son logları çekmek için kullanılır."""
    db = SessionLocal()
    try:
        logs = db.query(RiskLog).order_by(RiskLog.timestamp.desc()).limit(limit).all()
        return [
            {
                "id": l.id,
                "timestamp": l.timestamp.isoformat(),
                "person_id": l.person_id,
                "risk_level": l.risk_level,
                "bel_egimi": l.bel_egimi,
                "owas_data": f'{{"sirt":{l.sirt_skoru}, "kollar":{l.kol_skoru}, "bacaklar":{l.bacak_skoru}}}'
            }
            for l in logs
        ]
    finally:
        db.close()

def get_analytics_stats():
    """Analitik Dashboard için risk dağılım verilerini döndürür."""
    db = SessionLocal()
    try:
        risk_counts = db.query(RiskLog.risk_level, func.count(RiskLog.id)).group_by(RiskLog.risk_level).all()
        distribution = {row[0]: row[1] for row in risk_counts}
        
        # Risk seviyelerine varsayılan 0 ekle (Front-end'de hata olmaması için)
        safe = sum(v for k, v in distribution.items() if 'Güvenli' in k)
        warning = sum(v for k, v in distribution.items() if 'Dikkat' in k)
        danger = sum(v for k, v in distribution.items() if 'Tehlikeli' in k)
        
        return {
            "distribution": {
                "Güvenli": safe,
                "Dikkat": warning,
                "Tehlikeli": danger
            }
        }
    finally:
        db.close()
