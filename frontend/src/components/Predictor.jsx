import React, { useState, useEffect } from 'react';

const Predictor = ({ mappings, onPredict, loading, predictionResult, region, formatPrice, formatDistance }) => {
  // Local state for form fields
  const [year, setYear] = useState(2018);
  const [kmDriven, setKmDriven] = useState(80000); // Internal state always stored in Kilometers (KM)
  const [fuel, setFuel] = useState('Petrol');
  const [sellerType, setSellerType] = useState('Individual');
  const [transmission, setTransmission] = useState('Manual');
  const [owner, setOwner] = useState('First Owner');

  // Conversion ratio (1 Mile = 1.60934 Kilometers)
  const kmToMilesRatio = 1.60934;
  const exchangeRate = 83.5;

  // Load defaults from mappings if available
  useEffect(() => {
    if (mappings) {
      if (mappings.fuel && mappings.fuel.length > 0) setFuel(mappings.fuel[0]);
      if (mappings.seller_type && mappings.seller_type.length > 0) setSellerType(mappings.seller_type[0]);
      if (mappings.transmission && mappings.transmission.length > 0) setTransmission(mappings.transmission[0]);
      if (mappings.owner && mappings.owner.length > 0) setOwner(mappings.owner[0]);
    }
  }, [mappings]);

  // Form submit handler
  const handleSubmit = (e) => {
    e.preventDefault();
    onPredict({
      year,
      km_driven: Math.round(kmDriven),
      fuel,
      seller_type: sellerType,
      transmission,
      owner
    });
  };

  // Convert internal KM to display units (KM or Miles)
  const getDisplayDistance = () => {
    return region === 'US' ? Math.round(kmDriven / kmToMilesRatio) : kmDriven;
  };

  // Handle distance slider input based on current region
  const handleDistanceSliderChange = (e) => {
    const val = parseInt(e.target.value) || 0;
    if (region === 'US') {
      // Input was in miles, convert to KM internally
      setKmDriven(Math.round(val * kmToMilesRatio));
    } else {
      // Input was in km, set directly
      setKmDriven(val);
    }
  };

  // Simple depreciation calculation for help visualization
  const getDepreciationEstimate = () => {
    const age = new Date().getFullYear() - year;
    const kmPenalty = (kmDriven / 10000) * 1.5; // 1.5% off per 10k km
    const agePenalty = age * 8; // 8% off per year
    return Math.max(10, Math.round(100 - (kmPenalty + agePenalty)));
  };

  // Format secondary currency (helper for output details)
  const formatSecondaryPrice = (priceInINR) => {
    if (region === 'US') {
      // Display INR as secondary
      return new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        maximumFractionDigits: 0
      }).format(priceInINR);
    } else {
      // Display USD as secondary
      return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: 0
      }).format(priceInINR / exchangeRate);
    }
  };

  return (
    <div className="grid-cols-2" style={{ gap: '2rem', alignItems: 'stretch' }}>
      
      {/* Input Form Card */}
      <div className="glass-card">
        <h3 className="font-secondary mb-1" style={{ fontWeight: 700, fontSize: '1.4rem' }}>Vehicle Attributes</h3>
        <p className="color-text-secondary mb-4" style={{ fontSize: '0.85rem' }}>
          Select the specifications of the vehicle to predict its value in {region === 'IN' ? 'Indian' : 'US'} market terms.
        </p>
        
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          
          {/* Year Input (Slider) */}
          <div className="form-group">
            <div className="form-label">
              <span>Year of Manufacture</span>
              <span className="text-gradient" style={{ fontWeight: 700 }}>{year}</span>
            </div>
            <div className="range-slider-container">
              <input 
                type="range" 
                min="2000" 
                max="2026" 
                value={year}
                onChange={(e) => setYear(parseInt(e.target.value))}
                className="range-slider"
              />
              <span className="slider-val-box">{year}</span>
            </div>
          </div>

          {/* Dynamic Mileage Input (Miles for US, KM for India) */}
          <div className="form-group">
            <div className="form-label">
              <span>Odometer Mileage ({region === 'US' ? 'Miles' : 'Kilometers'})</span>
              <span className="text-gradient" style={{ fontWeight: 700 }}>
                {new Intl.NumberFormat(region === 'US' ? 'en-US' : 'en-IN').format(getDisplayDistance())} {region === 'US' ? 'mi' : 'km'}
              </span>
            </div>
            <div className="range-slider-container">
              <input 
                type="range" 
                min="0" 
                max={region === 'US' ? "150000" : "250000"} 
                step={region === 'US' ? "2000" : "5000"}
                value={getDisplayDistance()}
                onChange={handleDistanceSliderChange}
                className="range-slider"
              />
              <input 
                type="number" 
                value={getDisplayDistance()} 
                min="0"
                onChange={(e) => {
                  const val = parseInt(e.target.value) || 0;
                  if (region === 'US') {
                    setKmDriven(Math.round(val * kmToMilesRatio));
                  } else {
                    setKmDriven(val);
                  }
                }}
                className="form-input slider-val-box" 
                style={{ width: '100px', textAlign: 'right' }}
              />
            </div>
          </div>

          {/* Categorical Grid Selection */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
            
            {/* Fuel Type */}
            <div className="form-group">
              <label className="form-label">Fuel Type</label>
              <select className="form-select" value={fuel} onChange={(e) => setFuel(e.target.value)}>
                {mappings?.fuel ? (
                  mappings.fuel.map((f) => <option key={f} value={f}>{f}</option>)
                ) : (
                  ['CNG', 'Diesel', 'Electric', 'LPG', 'Petrol'].map(f => <option key={f} value={f}>{f}</option>)
                )}
              </select>
            </div>

            {/* Transmission */}
            <div className="form-group">
              <label className="form-label">Transmission</label>
              <select className="form-select" value={transmission} onChange={(e) => setTransmission(e.target.value)}>
                {mappings?.transmission ? (
                  mappings.transmission.map((t) => <option key={t} value={t}>{t}</option>)
                ) : (
                  ['Automatic', 'Manual'].map(t => <option key={t} value={t}>{t}</option>)
                )}
              </select>
            </div>

          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
            
            {/* Seller Type */}
            <div className="form-group">
              <label className="form-label">Seller Type</label>
              <select className="form-select" value={sellerType} onChange={(e) => setSellerType(e.target.value)}>
                {mappings?.seller_type ? (
                  mappings.seller_type.map((s) => <option key={s} value={s}>{s}</option>)
                ) : (
                  ['Dealer', 'Individual', 'Trustmark Dealer'].map(s => <option key={s} value={s}>{s}</option>)
                )}
              </select>
            </div>

            {/* Owner */}
            <div className="form-group">
              <label className="form-label">Ownership Level</label>
              <select className="form-select" value={owner} onChange={(e) => setOwner(e.target.value)}>
                {mappings?.owner ? (
                  mappings.owner.map((o) => <option key={o} value={o}>{o}</option>)
                ) : (
                  ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'].map(o => <option key={o} value={o}>{o}</option>)
                )}
              </select>
            </div>

          </div>

          {/* Submit Button */}
          <button 
            type="submit" 
            className="btn btn-primary" 
            disabled={loading}
            style={{ width: '100%', marginTop: '1rem', height: '50px' }}
          >
            {loading ? (
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <div className="loading-spinner" style={{ width: '20px', height: '20px', borderWidth: '2px' }}></div>
                <span>Analyzing Market...</span>
              </div>
            ) : (
              <span>Estimate Value</span>
            )}
          </button>

        </form>
      </div>

      {/* Prediction Output Card */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
        
        {/* Output Panel */}
        <div className="glass-card prediction-display-card" style={{ flexGrow: 1 }}>
          {loading ? (
            <div className="flex-center" style={{ flexDirection: 'column', gap: '1rem' }}>
              <div className="loading-spinner"></div>
              <p style={{ color: 'var(--color-text-secondary)', fontWeight: 600 }}>Calculating optimal valuation...</p>
            </div>
          ) : predictionResult !== null ? (
            <div>
              <span className="price-title">Valuation Result ({region === 'IN' ? 'India' : 'US'})</span>
              <div className="price-box">
                <h1 className="price-value-primary">
                  {formatPrice(predictionResult)}
                </h1>
                <p className="price-value-secondary">
                  ≈ {formatSecondaryPrice(predictionResult)}
                </p>
              </div>
              <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem', maxWidth: '300px', margin: '0 auto', lineHeight: 1.5 }}>
                Estimated using {region === 'IN' ? 'regional INR valuation coefficients' : 'exchange calibrated market adjustments'}.
              </p>
            </div>
          ) : (
            <div className="flex-center" style={{ flexDirection: 'column', gap: '1rem', color: 'var(--color-text-muted)' }}>
              <span style={{ fontSize: '3rem' }}>🚗</span>
              <h4 style={{ fontWeight: 600, color: 'var(--color-text-secondary)' }}>Valuation Hub</h4>
              <p style={{ fontSize: '0.8rem', maxWidth: '250px', lineHeight: 1.4 }}>
                Enter the details of the car and press the "Estimate Value" button.
              </p>
            </div>
          )}
        </div>

        {/* Feature Value Simulator / Insight */}
        <div className="glass-card">
          <h4 className="font-secondary mb-2" style={{ fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <span>📉</span> Value Retention Indicator
          </h4>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem', lineHeight: 1.5, marginBottom: '1.25rem' }}>
            A car's value drops over time due to depreciation. Based on the selected age and mileage, this car has:
          </p>

          <div className="flex-between mb-2" style={{ fontSize: '0.9rem' }}>
            <span>Retained Value Index</span>
            <span style={{ fontWeight: 700, color: getDepreciationEstimate() > 50 ? 'var(--success-color)' : 'var(--warning-color)' }}>
              {getDepreciationEstimate()}%
            </span>
          </div>

          <div style={{ height: '10px', backgroundColor: 'var(--border-color)', borderRadius: '5px', overflow: 'hidden' }}>
            <div 
              style={{ 
                height: '100%', 
                width: `${getDepreciationEstimate()}%`,
                background: getDepreciationEstimate() > 50 ? 'var(--accent-gradient)' : 'var(--primary-gradient)',
                borderRadius: '5px',
                transition: 'width 0.4s cubic-bezier(0.4, 0, 0.2, 1)'
              }}
            />
          </div>

          <p style={{ color: 'var(--color-text-muted)', fontSize: '0.75rem', marginTop: '1rem', lineHeight: 1.4 }}>
            💡 <strong>Tip:</strong> Cars with a Manual transmission generally retain a higher percentage of value in budget segments, whereas Automatic transmissions command premium values in luxury segments.
          </p>
        </div>

      </div>

    </div>
  );
};

export default Predictor;
