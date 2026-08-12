from pydantic import BaseModel
import pandas as pd


class PredictionRequest(BaseModel):
    time: int
    distance: float
    from_: str
    to: str
    flightType: str
    agency: str

    def to_dataframe_dict(self):
        return pd.DataFrame([{
            "time": self.time,
            "distance": self.distance,
            "from": self.from_,
            "to": self.to,
            "flightType": self.flightType,
            "agency": self.agency
        }])