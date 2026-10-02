from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime
from sqlalchemy.orm import declarative_base
import datetime

Base = declarative_base()

class ExperimentRecord(Base):
    __tablename__ = 'experiments'
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    
    # Datos de la prueba
    img_a_name = Column(String, nullable=False)
    img_b_name = Column(String, nullable=False)
    category = Column(String, nullable=False) # Genuino, Impostor, Suplantación
    expected_result = Column(String, nullable=False) # COINCIDE / NO COINCIDE
    
    # Resultados del algoritmo
    distance = Column(Float, nullable=False)
    threshold = Column(Float, nullable=False)
    algorithm_result = Column(String, nullable=False)
    
    # Evaluación
    is_correct = Column(Boolean, nullable=False)
    observations = Column(String, nullable=True)