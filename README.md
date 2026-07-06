# CarPredict AI - Premium Car Price Prediction & Analytics Dashboard

CarPredict AI is a premium, web-based machine learning application that predicts vehicle market valuations using a Random Forest Regressor. It transitions a standard Tkinter Python application into a stunning glassmorphic Single Page Application (SPA) driven by a high-performance **FastAPI** backend and a responsive **React (Vite)** frontend.

---

## 🚀 Key Features

*   **Premium Glassmorphic UI/UX**: A dark-theme styled dashboard with interactive slides, neon glows, SVG visual charts, and smooth fade-in animations.
*   **Dual-Region Calibration**: Toggle between 🇮🇳 **India (INR - ₹)** and 🇺🇸 **United States (USD - $)** markets. The system automatically converts prices (using currency indexes) and odometer distance units (Kilometers vs. Miles) across all charts and input forms.
*   **AI Advisor & Consultant**:
    *   **Value Retention Index**: A dynamic rating gauge (0-100%) reflecting the vehicle's demand status.
    *   **Value Support & Decay Lists**: Highlighted positive pros and negative cons affecting the car's price.
    *   **AI Chat Box**: Interactive pre-calibrated answers regarding prediction reasoning and value maximization.
    *   **5-Year Decay Curve**: Custom SVG line graphs forecasting future depreciation trends.
*   **Model Hub & Retraining**: Upload your own custom CSV dataset (via drag-and-drop), train the Random Forest regressor on the fly, compare metrics side-by-side (R² Accuracy, MAE, RMSE), and download the serialized Python pickle (`.pkl`) weights file.
*   **Depreciation Simulator**: Interactive simulation model demonstrating price curves over various ownership years and wear thresholds.

---

## 🛠️ Technology Stack

*   **Frontend**: React (Vite), HTML5, CSS3 (Custom Variables, Keyframe Animations, Glassmorphism).
*   **Backend**: FastAPI, Uvicorn, Python 3.10+.
*   **Machine Learning**: Scikit-Learn, Pandas, NumPy, Joblib.

---

## 📂 Project Structure

```text
Car-Price-Prediction-Using-Machine-Learning/
├── backend/
│   ├── app.py              # FastAPI application (endpoints: predict, stats, train, insights, download)
│   ├── model_manager.py    # Encapsulates Scikit-learn Random Forest model logic, encoding & mappings
│   └── requirements.txt    # Python library requirements (fastapi, scikit-learn, pandas, joblib)
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Dashboard.jsx   # Visual analytics cards & SVG historical price line/bar charts
│   │   │   ├── Predictor.jsx   # Interactive slider parameters & counter prediction widget
│   │   │   ├── AIAdvisor.jsx   # AI score ring, pros & cons, projection graph, & consultation chats
│   │   │   ├── ModelHub.jsx    # Drag-and-drop CSV uploads, metrics table, & model downloader
│   │   │   └── HelpCenter.jsx  # Ownership depreciation simulator, value checklist, & FAQs
│   │   ├── App.jsx             # Main SPA shell, navbar, theme toggler, and API handlers
│   │   ├── index.css           # Styling system (gradients, glassmorphism, responsive cards)
│   │   └── main.jsx            # React mounting hook
│   ├── index.html              # HTML5 template (SEO metadata, viewport, branding titles)
│   └── package.json            # Node.json dependency list (React 18+, Vite)
├── car_data.csv            # Default dataset used for training and stats computation
├── car_price_predictor_model.pkl   # Serialized Random Forest model pickle
├── run.bat                 # Multi-server automatic launcher (starts backend & frontend together)
└── README.md               # User manual & documentation
```

---

## ⚙️ Getting Started & Running

### ⚡ Option A: Quick Start (Recommended for Windows)
1. Simply double-click the [run.bat](file:///d:/New%20folder/Car-Price-Prediction-Using-Machine-Learning/run.bat) script in the root directory.
2. It will automatically spin up the FastAPI uvicorn server (port 8000), launch the Vite React dev server (port 5173), and open the browser dashboard for you.

### 🐍 Option B: Manual Setup

#### 1. Setup Backend
Open a terminal in the project root folder and execute:
```powershell
# Create Virtual Environment
python -m venv venv

# Activate Environment
.\venv\Scripts\activate

# Install Requirements
pip install -r backend/requirements.txt

# Launch FastAPI Backend
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

#### 2. Setup Frontend
Open a secondary terminal in the `frontend` folder and execute:
```bash
# Install node modules
npm install

# Run Vite dev server
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your web browser.

---

## 🧠 Machine Learning Engine Explanation

The core prediction is handled by a **Random Forest Regressor** configured with 100 decision trees. 

### Data Preprocessing
1.  **Handling Missing Data**: Missing parameters are resolved by list-wise dropping, ensuring dataset integrity.
2.  **Label Encoding**: Categorical fields (`fuel`, `seller_type`, `transmission`, `owner`) are parsed and converted to numerical indexes lexicographically before feeding to the model:
    *   **Fuel**: CNG (0), Diesel (1), Electric (2), LPG (3), Petrol (4)
    *   **Seller Type**: Dealer (0), Individual (1), Trustmark Dealer (2)
    *   **Transmission**: Automatic (0), Manual (1)
    *   **Owner**: First Owner (0), Fourth & Above (1), Second (2), Test Drive Car (3), Third (4)

### Performance Evaluation
The model splits the dataset into a **80% Training Set** and a **20% Test validation set** to gauge predictive performance:
*   **R² Score (R-squared)**: `~0.89` (Shows that 89% of car valuation variance is captured by our parameters).
*   **MAE (Mean Absolute Error)**: Average absolute deviation.
*   **RMSE (Root Mean Square Error)**: Standard error distribution, highlighting major outlier predictions.
