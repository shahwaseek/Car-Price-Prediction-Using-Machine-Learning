import React, { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import Predictor from './components/Predictor';
import ModelHub from './components/ModelHub';
import HelpCenter from './components/HelpCenter';
import AIAdvisor from './components/AIAdvisor';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 
  (window.location.port === '5173' ? 'http://localhost:8000' : window.location.origin);

function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [theme, setTheme] = useState('dark');
  const [region, setRegion] = useState('IN'); // 'IN' (India) or 'US' (United States)
  const [isOnline, setIsOnline] = useState(false);
  
  // App-level data states
  const [stats, setStats] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [modelLoading, setModelLoading] = useState(true);
  
  // Predict States
  const [predictLoading, setPredictLoading] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);
  const [currentInputs, setCurrentInputs] = useState(null);

  // Train State
  const [trainLoading, setTrainLoading] = useState(false);

  // Exchange rate config (1 USD = 83.5 INR)
  const exchangeRate = 83.5;
  const kmToMilesRatio = 1.60934;

  // Toggle Dark/Light Theme
  const toggleTheme = () => {
    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    setTheme(nextTheme);
    document.documentElement.setAttribute('data-theme', nextTheme);
  };

  // Pricing Helpers
  const formatPrice = (priceInINR) => {
    if (priceInINR === undefined || priceInINR === null) return 'N/A';
    
    if (region === 'US') {
      const priceInUSD = priceInINR / exchangeRate;
      return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: 0
      }).format(priceInUSD);
    } else {
      return new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        maximumFractionDigits: 0
      }).format(priceInINR);
    }
  };

  // Distance Helpers
  const formatDistance = (km) => {
    if (km === undefined || km === null) return 'N/A';
    
    if (region === 'US') {
      const miles = km / kmToMilesRatio;
      return `${new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(miles)} miles`;
    } else {
      return `${new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 }).format(km)} km`;
    }
  };

  // Fetch initial statistics and model metadata
  const fetchData = async () => {
    setStatsLoading(true);
    setModelLoading(true);
    try {
      // Test API health & get stats
      const statsRes = await fetch(`${API_BASE_URL}/api/stats`);
      if (statsRes.ok) {
        const statsData = await statsRes.json();
        setStats(statsData);
        setIsOnline(true);
      } else {
        setIsOnline(false);
      }
      
      // Get model info
      const modelRes = await fetch(`${API_BASE_URL}/api/model-info`);
      if (modelRes.ok) {
        const modelData = await modelRes.json();
        setModelInfo(modelData);
      }
    } catch (err) {
      console.error("API Connection Error:", err);
      setIsOnline(false);
    } finally {
      setStatsLoading(false);
      setModelLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
    // Setup health check ping interval every 15 seconds
    const interval = setInterval(async () => {
      try {
        const ping = await fetch(`${API_BASE_URL}/api/model-info`);
        setIsOnline(ping.ok);
      } catch (err) {
        setIsOnline(false);
      }
    }, 15000);

    return () => clearInterval(interval);
  }, []);

  // Handle price prediction call
  const handlePredict = async (inputs) => {
    setPredictLoading(true);
    setPredictionResult(null);
    setCurrentInputs(inputs);
    
    // If input is in miles (US Mode), convert to KM for ML Model
    let apiInputs = { ...inputs };
    if (region === 'US') {
      apiInputs.km_driven = Math.round(inputs.km_driven * kmToMilesRatio);
    }

    try {
      const res = await fetch(`${API_BASE_URL}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(apiInputs)
      });
      if (res.ok) {
        const data = await res.json();
        setPredictionResult(data.predicted_price);
      } else {
        const errData = await res.json();
        alert(`Prediction Error: ${errData.detail || 'Unknown error'}`);
      }
    } catch (err) {
      console.error(err);
      alert("Failed to connect to prediction server.");
    } finally {
      setPredictLoading(false);
    }
  };

  // Handle custom dataset uploading and training
  const handleTrainModel = async (file) => {
    setTrainLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${API_BASE_URL}/api/train`, {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        const data = await res.json();
        alert("Success! Model retrained on new dataset and saved.");
        
        // Refresh local stats and model information
        fetchData();
        return data;
      } else {
        const errData = await res.json();
        throw new Error(errData.detail || "Training failed.");
      }
    } catch (err) {
      console.error(err);
      alert(`Failed to retrain model: ${err.message}`);
      throw err;
    } finally {
      setTrainLoading(false);
    }
  };

  return (
    <div className="app-container">
      
      {/* Sidebar Navigation */}
      <aside className="sidebar">
        <div>
          <div className="logo-section">
            <div className="logo-icon">C</div>
            <span className="logo-text">CarPredict AI</span>
          </div>

          <ul className="nav-links">
            <li className="nav-item">
              <button 
                className={`nav-link ${activeTab === 'dashboard' ? 'active' : ''}`}
                onClick={() => setActiveTab('dashboard')}
              >
                <span>📊</span> Dashboard
              </button>
            </li>
            <li className="nav-item">
              <button 
                className={`nav-link ${activeTab === 'predict' ? 'active' : ''}`}
                onClick={() => setActiveTab('predict')}
              >
                <span>🎯</span> Predict Value
              </button>
            </li>
            <li className="nav-item">
              <button 
                className={`nav-link ${activeTab === 'aiadvisor' ? 'active' : ''}`}
                onClick={() => setActiveTab('aiadvisor')}
              >
                <span>🧠</span> AI Advisor
              </button>
            </li>
            <li className="nav-item">
              <button 
                className={`nav-link ${activeTab === 'modelhub' ? 'active' : ''}`}
                onClick={() => setActiveTab('modelhub')}
              >
                <span>⚡</span> Model Hub
              </button>
            </li>
            <li className="nav-item">
              <button 
                className={`nav-link ${activeTab === 'help' ? 'active' : ''}`}
                onClick={() => setActiveTab('help')}
              >
                <span>📖</span> Help Center
              </button>
            </li>
          </ul>
        </div>

        <div className="sidebar-footer">
          {/* Region Switcher */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
            <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--color-text-secondary)', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Market Region</span>
            <div style={{ display: 'flex', gap: '0.25rem', border: '1px solid var(--border-color)', borderRadius: '10px', padding: '0.2rem', backgroundColor: 'rgba(0, 0, 0, 0.2)' }}>
              <button 
                onClick={() => setRegion('IN')}
                style={{
                  flex: 1,
                  padding: '0.4rem',
                  borderRadius: '7px',
                  border: 'none',
                  fontSize: '0.8rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  backgroundColor: region === 'IN' ? 'var(--primary-color)' : 'transparent',
                  color: region === 'IN' ? 'white' : 'var(--color-text-secondary)',
                  transition: 'all 0.2s ease'
                }}
              >
                🇮🇳 India (₹)
              </button>
              <button 
                onClick={() => setRegion('US')}
                style={{
                  flex: 1,
                  padding: '0.4rem',
                  borderRadius: '7px',
                  border: 'none',
                  fontSize: '0.8rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  backgroundColor: region === 'US' ? 'var(--primary-color)' : 'transparent',
                  color: region === 'US' ? 'white' : 'var(--color-text-secondary)',
                  transition: 'all 0.2s ease'
                }}
              >
                🇺🇸 US ($)
              </button>
            </div>
          </div>

          <button className="theme-toggle-btn" onClick={toggleTheme}>
            {theme === 'dark' ? '☀️ Light Mode' : '🌙 Dark Mode'}
          </button>
          
          <div className="connection-status">
            <span className={`status-dot ${isOnline ? 'online' : 'offline'}`}></span>
            <span>API Server: {isOnline ? 'Online' : 'Offline'}</span>
          </div>
        </div>
      </aside>

      {/* Main Page Area */}
      <main className="main-content">
        
        {/* Header Bar */}
        <header className="top-bar">
          <div className="page-title">
            <h1 className="font-secondary">
              {activeTab === 'dashboard' && 'Market Dashboard'}
              {activeTab === 'predict' && 'Price Predictor'}
              {activeTab === 'aiadvisor' && 'AI Market Advisor'}
              {activeTab === 'modelhub' && 'Model Hub & Analytics'}
              {activeTab === 'help' && 'Knowledge Center'}
            </h1>
            <p>
              {activeTab === 'dashboard' && `Overview of automotive market prices and historical distributions (${region === 'IN' ? 'India / INR' : 'United States / USD'})`}
              {activeTab === 'predict' && `Evaluate the current value of your vehicle using Random Forest machine learning (${region === 'IN' ? 'India / INR' : 'United States / USD'})`}
              {activeTab === 'aiadvisor' && `Advanced trust indexes, value retention metrics, depreciation decays, and smart AI consulting`}
              {activeTab === 'modelhub' && 'Retrain models on custom datasets and download trained model parameters'}
              {activeTab === 'help' && 'Learn how prediction systems calculate values and how to preserve resale worth'}
            </p>
          </div>
          
          {!isOnline && (
            <div className="glass-card" style={{ padding: '0.75rem 1.25rem', border: '1px solid rgba(244, 63, 94, 0.3)', backgroundColor: 'rgba(244, 63, 94, 0.05)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span style={{ animation: 'spin 2s linear infinite' }}>⚠️</span>
              <span style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--danger-color)' }}>
                Waiting for Backend API Server connection...
              </span>
            </div>
          )}
        </header>

        {/* Tab Switcher Content */}
        <div style={{ flexGrow: 1 }}>
          {activeTab === 'dashboard' && (
            <Dashboard 
              stats={stats} 
              loading={statsLoading} 
              region={region}
              formatPrice={formatPrice}
              formatDistance={formatDistance}
            />
          )}

          {activeTab === 'predict' && (
            <Predictor 
              mappings={modelInfo?.mappings} 
              onPredict={handlePredict} 
              loading={predictLoading}
              predictionResult={predictionResult}
              region={region}
              formatPrice={formatPrice}
              formatDistance={formatDistance}
            />
          )}

          {activeTab === 'aiadvisor' && (
            <AIAdvisor 
              mappings={modelInfo?.mappings}
              predictionResult={predictionResult}
              currentInputs={currentInputs}
              apiBaseUrl={API_BASE_URL}
              region={region}
              formatPrice={formatPrice}
            />
          )}

          {activeTab === 'modelhub' && (
            <ModelHub 
              activeModelInfo={modelInfo} 
              onTrainModel={handleTrainModel} 
              loading={trainLoading}
              apiBaseUrl={API_BASE_URL}
              formatPrice={formatPrice}
            />
          )}

          {activeTab === 'help' && (
            <HelpCenter 
              region={region}
              formatPrice={formatPrice}
            />
          )}
        </div>

      </main>

    </div>
  );
}

export default App;
