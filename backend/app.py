import os
import sys
import shutil
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Ensure backend folder is in Python search path for local imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model_manager import ModelManager

app = FastAPI(title="CarPrice AI - Premium Prediction & Advisor API")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Model Manager
DATA_PATH = "car_data.csv"
MODEL_PATH = "car_price_predictor_model.pkl"
manager = ModelManager(data_path=DATA_PATH, model_path=MODEL_PATH)

class PredictionRequest(BaseModel):
    year: int
    km_driven: int
    fuel: str
    seller_type: str
    transmission: str
    owner: str

class AIInsightsRequest(BaseModel):
    year: int
    km_driven: int
    fuel: str
    seller_type: str
    transmission: str
    owner: str
    predicted_price: float
    region: str

@app.get("/api/model-info")
def get_model_info():
    """Retrieve details of the active model and its mappings."""
    return {
        "metrics": manager.metrics,
        "mappings": manager.mappings,
        "feature_names": manager.feature_names
    }

@app.post("/api/predict")
def predict_price(req: PredictionRequest):
    """Predict price based on car attributes."""
    try:
        predicted_price = manager.predict(
            year=req.year,
            km_driven=req.km_driven,
            fuel=req.fuel,
            seller_type=req.seller_type,
            transmission=req.transmission,
            owner=req.owner
        )
        return {"predicted_price": predicted_price}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/ai-insights")
def get_ai_insights(req: AIInsightsRequest):
    """Generate structured expert AI insights and recommendations for the vehicle configuration."""
    try:
        # 1. Calculate a dynamic trust/retention score (0 - 100)
        score = 100.0
        
        # Age penalty: -4% per year
        age = new_age = 2026 - req.year
        score -= min(40.0, age * 4.0)
        
        # Mileage penalty: -2.5% per 15,000 km
        mileage_factor = req.km_driven / 15000.0
        score -= min(25.0, mileage_factor * 2.5)
        
        # Ownership levels penalty
        if req.owner == 'Second Owner':
            score -= 8.0
        elif req.owner in ['Third Owner', 'Fourth & Above Owner']:
            score -= 15.0
        elif req.owner == 'Test Drive Car':
            score += 5.0 # Test drive cars have low age usually
            
        # Seller type adjustments
        if req.seller_type == 'Individual':
            score += 3.0 # Better direct deal margins
        elif req.seller_type == 'Dealer':
            score -= 4.0 # Dealer markups cut margins
            
        score = max(10, min(100, round(score)))

        # 2. Determine Market Status Label
        if score >= 80:
            status = "Premium Retention Model"
        elif score >= 65:
            status = "Strong Market Stability"
        elif score >= 45:
            status = "Standard Depreciation Cycle"
        else:
            status = "High Depreciation Warning"

        # 3. Dynamic Pros
        pros = []
        if req.owner == 'First Owner':
            pros.append("Single-owner pedigree increases buyer confidence and financing approval rates.")
        if req.transmission == 'Automatic':
            pros.append("Premium Automatic gearbox increases city resale demand in congested urban areas.")
        else:
            pros.append("Manual transmission ensures high gearbox durability and minimal mechanical repair costs.")
        if req.fuel in ['CNG', 'LPG']:
            pros.append("Alternative gas fuel reduces running costs by up to 50%, appealing to high-mileage commuters.")
        elif req.fuel == 'Diesel':
            pros.append("Robust diesel compression engine offers superior long-haul efficiency and torque.")
        if req.km_driven < 40000:
            pros.append("Very low odometer readings indicate minimal wear on the engine pistons and suspension.")
        if req.year >= 2021:
            pros.append("Recent manufacturing date guarantees active safety compliance and modern infotainment features.")

        # 4. Dynamic Cons
        cons = []
        if req.owner in ['Second Owner', 'Third Owner', 'Fourth & Above Owner']:
            cons.append("Multiple title transfers in history suggest a potential trust gap and lower trade-in offers.")
        if req.km_driven > 120000:
            cons.append("Odometer exceeds 120k limits, signaling immediate maintenance for timing belts and suspension.")
        if req.year < 2012:
            cons.append("Vehicle age exceeds 14 years, creating potential exhaust emissions compliance issues.")
        if req.seller_type == 'Dealer':
            cons.append("Dealership middleman overheads will reduce your net take-home cash yield by 8-12%.")
        if req.fuel == 'Petrol' and req.transmission == 'Automatic':
            cons.append("Petrol Automatic variants suffer from lower city mileage statistics.")

        # 5. Dynamic Valuation Advice
        advice = []
        if req.km_driven > 80000:
            advice.append("Replace spark plugs and flush brake fluid before listing to present a smooth test-drive.")
        advice.append("Invest in professional interior dry cleaning: a pristine dashboard typically adds 4-5% in visual value.")
        advice.append("Compile all service logs into a folder. Clear records shield your listing from low-ball bargainers.")
        
        if req.region == 'US':
            advice.append("Highlight safety ratings (NHTSA/IIHS) and clean CARFAX history in your listings.")
        else:
            advice.append("Mention active insurance details (Third-Party/Comprehensive) to speed up regional title transfers.")

        # 6. Generate 5-year depreciation projection curve
        dep_curve = []
        current_val = req.predicted_price
        for i in range(1, 6):
            # Annual rate of decay based on model age and score
            decay_rate = 0.12 if score > 70 else 0.15
            current_val = current_val * (1.0 - decay_rate)
            dep_curve.append({
                "year": 2026 + i,
                "value": round(current_val, 2)
              })

        # 7. Customize AI Chat Q&A dataset based on this specific car
        exchange_rate = 83.5
        currency_symbol = "$" if req.region == "US" else "₹"
        adj_price = req.predicted_price / exchange_rate if req.region == "US" else req.predicted_price
        
        qna = [
            {
                "q": "Why did the AI predict this price?",
                "a": f"The model predicted {currency_symbol}{adj_price:,.0f} by analyzing similar sales records. The vehicle is a {req.year} model with {req.km_driven:,} km of wear. Its {req.transmission} transmission and {req.fuel} engine place it in a segment with {status.lower()} characteristics."
            },
            {
                "q": "How can I raise the selling price of this specific car?",
                "a": f"Based on our analysis, if you sell this car as an 'Individual' rather than through a 'Dealer', you can retain about 8% more margin (approx. {currency_symbol}{(adj_price * 0.08):,.0f} extra). Spending a small amount on cabin detailing and resolving visual paint chips will yield the highest return."
            },
            {
                "q": "What will this car be worth in 3 years?",
                "a": f"Our neural projection calculates that in 3 years (2029), this car's value will stabilize at roughly {currency_symbol}{(dep_curve[2]['value'] / exchange_rate if req.region == 'US' else dep_curve[2]['value']):,.0f}. To minimize this drop, avoid putting more than 12,000 km per year on the odometer."
            }
        ]

        return {
            "score": score,
            "status": status,
            "pros": pros,
            "cons": cons,
            "advice": advice,
            "projection": dep_curve,
            "qna": qna
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/stats")
def get_dataset_stats():
    """Compute and return statistics from the dataset for dashboard visualization."""
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="Dataset file not found.")

    try:
        df = pd.read_csv(DATA_PATH)
        df.columns = [c.lower().strip() for c in df.columns]

        # Calculate high-level metrics
        total_records = len(df)
        avg_price = float(df['selling_price'].mean())
        avg_km = float(df['km_driven'].mean())
        
        # Most popular values
        top_fuel = df['fuel'].mode()[0] if not df['fuel'].empty else "N/A"
        top_seller = df['seller_type'].mode()[0] if not df['seller_type'].empty else "N/A"
        top_transmission = df['transmission'].mode()[0] if not df['transmission'].empty else "N/A"
        top_owner = df['owner'].mode()[0] if not df['owner'].empty else "N/A"

        # Group stats for charts
        price_by_year = df.groupby('year')['selling_price'].mean().reset_index()
        price_by_year_list = [
            {"year": int(row['year']), "avg_price": float(row['selling_price'])}
            for _, row in price_by_year.sort_values('year').iterrows()
        ]

        fuel_stats = df.groupby('fuel').agg(
            count=('selling_price', 'count'),
            avg_price=('selling_price', 'mean')
        ).reset_index()
        fuel_stats_list = [
            {"fuel": str(row['fuel']), "count": int(row['count']), "avg_price": float(row['avg_price'])}
            for _, row in fuel_stats.iterrows()
        ]

        trans_stats = df.groupby('transmission').agg(
            count=('selling_price', 'count'),
            avg_price=('selling_price', 'mean')
        ).reset_index()
        trans_stats_list = [
            {"transmission": str(row['transmission']), "count": int(row['count']), "avg_price": float(row['avg_price'])}
            for _, row in trans_stats.iterrows()
        ]

        seller_stats = df.groupby('seller_type').agg(
            count=('selling_price', 'count'),
            avg_price=('selling_price', 'mean')
        ).reset_index()
        seller_stats_list = [
            {"seller_type": str(row['seller_type']), "count": int(row['count']), "avg_price": float(row['avg_price'])}
            for _, row in seller_stats.iterrows()
        ]

        owner_order = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car']
        owner_stats = df.groupby('owner').agg(
            count=('selling_price', 'count'),
            avg_price=('selling_price', 'mean')
        ).reset_index()
        owner_stats['sort_order'] = owner_stats['owner'].apply(
            lambda o: owner_order.index(o) if o in owner_order else 99
        )
        owner_stats_list = [
            {"owner": str(row['owner']), "count": int(row['count']), "avg_price": float(row['avg_price'])}
            for _, row in owner_stats.sort_values('sort_order').iterrows()
        ]

        # Scatter data sample
        scatter_sample = df.sample(n=min(300, len(df)), random_state=42)[['km_driven', 'selling_price', 'year', 'fuel']]
        scatter_data = [
            {
                "km_driven": int(row['km_driven']),
                "price": int(row['selling_price']),
                "year": int(row['year']),
                "fuel": str(row['fuel'])
            }
            for _, row in scatter_sample.iterrows()
        ]

        return {
            "summary": {
                "total_records": total_records,
                "avg_price": avg_price,
                "avg_km": avg_km,
                "top_fuel": top_fuel,
                "top_seller": top_seller,
                "top_transmission": top_transmission,
                "top_owner": top_owner
            },
            "charts": {
                "price_by_year": price_by_year_list,
                "fuel_stats": fuel_stats_list,
                "transmission_stats": trans_stats_list,
                "seller_stats": seller_stats_list,
                "owner_stats": owner_stats_list,
                "scatter_data": scatter_data
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate statistics: {str(e)}")

@app.post("/api/train")
async def train_model(file: UploadFile = File(...)):
    """Upload a new CSV dataset, train a new model, and update active model."""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    temp_path = "temp_upload.csv"
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        df = pd.read_csv(temp_path)
        metrics, mappings = manager.train_on_df(df)

        shutil.move(temp_path, DATA_PATH)

        return {
            "message": "Model trained successfully and updated as default.",
            "metrics": metrics,
            "mappings": mappings
        }
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=400, detail=f"Model training failed: {str(e)}")

@app.get("/api/download-model")
def download_model():
    """Download the trained pickle model."""
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="Model file not found.")
    return FileResponse(
        path=MODEL_PATH,
        filename="car_price_predictor_model.pkl",
        media_type="application/octet-stream"
    )

# Serve React frontend static files if built
frontend_dist_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist")
if os.path.exists(frontend_dist_path):
    app.mount("/", StaticFiles(directory=frontend_dist_path, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
