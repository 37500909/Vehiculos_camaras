from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List

class DetectionBase(BaseModel):
    plate_text: str
    original_plate_text: str
    confidence: float
    vehicle_class: str
    vehicle_image_path: str
    plate_image_path: str
    verified: bool = False

class DetectionCreate(DetectionBase):
    pass

class DetectionUpdate(BaseModel):
    plate_text: str
    verified: bool = True

class DetectionOut(DetectionBase):
    id: int
    timestamp: datetime
    verified_at: Optional[datetime] = None

    class Config:
        from_attributes = True

class SettingsUpdate(BaseModel):
    camera_url: Optional[str] = None
    roi: Optional[List[List[float]]] = None
