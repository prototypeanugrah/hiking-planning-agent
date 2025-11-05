from math import asin, cos, radians, sin, sqrt
from typing import List

from pydantic import BaseModel, Field


def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """
    Calculate the great circle distance in kilometers between two points
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])

    # haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    r = 6378  # Radius of earth in kilometers. Use 3956 for miles. Determines return value units.
    return c * r


class GetActivitiesAndFeatures(BaseModel):
    """Get activities and features of a given trail name"""

    trail_name: str = Field(..., description="The name of the trail")
    activities: List[str] = Field(
        ..., description="The activities that can be done on the trail"
    )
    features: List[str] = Field(..., description="The features of the trail")


class OutputSchema(BaseModel):
    """Schema for response."""

    answer: str = Field(..., description="The answer to the user query")
    justification: str = Field(..., description="The justification for the answer")


class CalculateDistance(BaseModel):
    """Calculate the distance between two points on the earth."""

    lon1: float = Field(..., description="The longitude of the first point")
    lat1: float = Field(..., description="The latitude of the first point")
    lon2: float = Field(..., description="The longitude of the second point")
    lat2: float = Field(..., description="The latitude of the second point")


class CalculateTime(BaseModel):
    """Calculate the time it takes to travel between two points on the earth."""

    distance: float = Field(..., description="The distance between the two points")
    mode_of_transport: str = Field(..., description="The mode of transport")
    time: float = Field(
        ..., description="The time it takes to travel between the two points"
    )


class GetWeather(BaseModel):
    """Get the weather for a given city."""

    city: str = Field(..., description="The city to get the weather for")
