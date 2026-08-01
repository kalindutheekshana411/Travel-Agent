from typing import Dict, Any, List

# Inter-city travel distance & travel duration matrix in Sri Lanka
DISTANCE_MATRIX = {
    ("Colombo", "Kandy"): {"km": 115, "hours": 3.5, "mode": "Scenic Train / Expressway"},
    ("Kandy", "Sigiriya"): {"km": 90, "hours": 2.5, "mode": "Private Vehicle / Bus"},
    ("Sigiriya", "Polonnaruwa"): {"km": 58, "hours": 1.2, "mode": "Private Vehicle"},
    ("Kandy", "Nuwara Eliya"): {"km": 75, "hours": 2.5, "mode": "Highland Train / Car"},
    ("Nuwara Eliya", "Ella"): {"km": 55, "hours": 2.5, "mode": "Iconic Blue Train"},
    ("Kandy", "Ella"): {"km": 140, "hours": 6.5, "mode": "Highland Scenic Railway"},
    ("Ella", "Yala"): {"km": 95, "hours": 2.2, "mode": "Private Vehicle / Taxi"},
    ("Yala", "Mirissa"): {"km": 120, "hours": 2.5, "mode": "Southern Expressway"},
    ("Mirissa", "Galle"): {"km": 35, "hours": 0.8, "mode": "Coastal Highway / TukTuk"},
    ("Galle", "Colombo"): {"km": 125, "hours": 2.0, "mode": "Southern Expressway"},
    ("Colombo", "Trincomalee"): {"km": 265, "hours": 5.5, "mode": "Express Bus / Train"},
    ("Colombo", "Jaffna"): {"km": 395, "hours": 6.5, "mode": "Yal Devi Express Train"}
}

class DistanceCalculatorTool:
    """Tool to estimate distance, travel time, and transport modes between Sri Lankan hubs."""

    def name(self) -> str:
        return "distance_and_route_calculator"

    def execute(self, origin: str, destination: str) -> Dict[str, Any]:
        key = (origin, destination)
        reverse_key = (destination, origin)

        if key in DISTANCE_MATRIX:
            res = DISTANCE_MATRIX[key]
            return {"origin": origin, "destination": destination, "distance_km": res["km"], "duration_hours": res["hours"], "recommended_mode": res["mode"]}
        elif reverse_key in DISTANCE_MATRIX:
            res = DISTANCE_MATRIX[reverse_key]
            return {"origin": origin, "destination": destination, "distance_km": res["km"], "duration_hours": res["hours"], "recommended_mode": res["mode"]}
        else:
            return {"origin": origin, "destination": destination, "distance_km": 100, "duration_hours": 3.0, "recommended_mode": "Private Car / Taxi"}

class BudgetEstimatorTool:
    """Tool to calculate detailed Sri Lankan Rupee (LKR / Rs.) budget breakdowns."""

    COST_PER_DAY_PERSON_LKR = {
        "Budget": {"stay": 4500, "food": 3000, "transport": 1500, "activities": 1500},
        "Mid-Range": {"stay": 13500, "food": 7500, "transport": 5000, "activities": 4000},
        "Luxury": {"stay": 55000, "food": 20000, "transport": 15000, "activities": 10000}
    }

    def name(self) -> str:
        return "budget_breakdown_estimator_lkr"

    def execute(self, duration_days: int, travelers_count: int, budget_level: str) -> Dict[str, Any]:
        tier = budget_level if budget_level in self.COST_PER_DAY_PERSON_LKR else "Mid-Range"
        rates = self.COST_PER_DAY_PERSON_LKR[tier]

        total_stay = rates["stay"] * duration_days * travelers_count
        total_food = rates["food"] * duration_days * travelers_count
        total_transport = rates["transport"] * duration_days * travelers_count
        total_activities = rates["activities"] * duration_days * travelers_count

        total_estimated_lkr = total_stay + total_food + total_transport + total_activities

        return {
            "duration_days": duration_days,
            "travelers_count": travelers_count,
            "budget_level": tier,
            "currency": "LKR (Rs.)",
            "breakdown_lkr": {
                "accommodation": round(total_stay, 2),
                "food_and_dining": round(total_food, 2),
                "local_transport": round(total_transport, 2),
                "attractions_and_tickets": round(total_activities, 2)
            },
            "total_estimated_lkr": round(total_estimated_lkr, 2),
            "per_person_per_day_lkr": round(total_estimated_lkr / (duration_days * travelers_count), 2)
        }
