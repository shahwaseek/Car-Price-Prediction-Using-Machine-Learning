import React, { useState, useEffect } from 'react';

const AIAdvisor = ({ mappings, predictionResult, currentInputs, apiBaseUrl, region, formatPrice }) => {
  const [insights, setInsights] = useState(null);
  const [loading, setLoading] = useState(false);
  const [selectedQuestion, setSelectedQuestion] = useState(null);
  const [answer, setAnswer] = useState('');
  const [answerLoading, setAnswerLoading] = useState(false);

  const exchangeRate = 83.5;

  // Local state for advisor details (defaults to parent predictor current inputs)
  const [year, setYear] = useState(currentInputs?.year || 2018);
  const [kmDriven, setKmDriven] = useState(currentInputs?.km_driven || 80000);
  const [fuel, setFuel] = useState(currentInputs?.fuel || 'Petrol');
  const [sellerType, setSellerType] = useState(currentInputs?.seller_type || 'Individual');
  const [transmission, setTransmission] = useState(currentInputs?.transmission || 'Manual');
  const [owner, setOwner] = useState(currentInputs?.owner || 'First Owner');

  // Trigger insights calculation
  const generateInsights = async (targetPrice = null) => {
    setLoading(true);
    setInsights(null);
    setSelectedQuestion(null);
    setAnswer('');
    
    try {
      // 1. If we don't have a pre-computed prediction price, run predictor first
      let price = targetPrice;
      if (!price) {
        const kmToMilesRatio = 1.60934;
        const apiKm = region === 'US' ? Math.round(kmDriven * kmToMilesRatio) : kmDriven;

        const predRes = await fetch(`${apiBaseUrl}/api/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ year, km_driven: apiKm, fuel, seller_type: sellerType, transmission, owner })
        });
        if (predRes.ok) {
          const predData = await predRes.json();
          price = predData.predicted_price;
        } else {
          price = 450000; // Fallback
        }
      }

      // 2. Fetch AI Insights
      const res = await fetch(`${apiBaseUrl}/api/ai-insights`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          year,
          km_driven: region === 'US' ? Math.round(kmDriven * 1.60934) : kmDriven,
          fuel,
          seller_type: sellerType,
          transmission,
          owner,
          predicted_price: price,
          region
        })
      });

      if (res.ok) {
        const data = await res.json();
        setInsights(data);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  // Run automatically on mount if we have a prediction result
  useEffect(() => {
    if (predictionResult) {
      generateInsights(predictionResult);
    }
  }, [predictionResult]);

  // Handle Q&A selection
  const handleAskQuestion = (idx, qnaItem) => {
    setSelectedQuestion(idx);
    setAnswerLoading(true);
    setAnswer('');
    
    // Simulate smart thinking/typing effect
    setTimeout(() => {
      setAnswer(qnaItem.a);
      setAnswerLoading(false);
    }, 600);
  };

  const getScoreColor = (score) => {
    if (score >= 80) return 'var(--success-color)';
    if (score >= 60) return 'var(--warning-color)';
    return 'var(--danger-color)';
  };

  // Convert and format custom price stats for US/IN
  const formatInsightPrice = (valInINR) => {
    return formatPrice(valInINR);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      
      {/* Selection Panel & Sentiment Overview */}
      <div className="grid-cols-2" style={{ gap: '2rem' }}>
        
        {/* Car selector card */}
        <div className="glass-card">
          <h3 className="font-secondary mb-2" style={{ fontWeight: 700, fontSize: '1.25rem' }}>AI Analyst Input</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem', marginBottom: '1.25rem' }}>
            Adjust the configurations to let our automotive AI analyze market coefficients:
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <div className="form-group">
                <label className="form-label" style={{ fontSize: '0.75rem' }}>Year</label>
                <select className="form-select" value={year} onChange={(e) => setYear(parseInt(e.target.value))}>
                  {Array.from({ length: 27 }, (_, i) => 2026 - i).map(y => <option key={y} value={y}>{y}</option>)}
                </select>
              </div>

              <div className="form-group">
                <label className="form-label" style={{ fontSize: '0.75rem' }}>Mileage ({region === 'US' ? 'Miles' : 'KM'})</label>
                <input 
                  type="number" 
                  value={kmDriven} 
                  onChange={(e) => setKmDriven(parseInt(e.target.value) || 0)}
                  className="form-input" 
                />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <div className="form-group">
                <label className="form-label" style={{ fontSize: '0.75rem' }}>Fuel</label>
                <select className="form-select" value={fuel} onChange={(e) => setFuel(e.target.value)}>
                  {mappings?.fuel ? mappings.fuel.map(f => <option key={f} value={f}>{f}</option>) : 
                    ['CNG', 'Diesel', 'Electric', 'LPG', 'Petrol'].map(f => <option key={f} value={f}>{f}</option>)}
                </select>
              </div>

              <div className="form-group">
                <label className="form-label" style={{ fontSize: '0.75rem' }}>Transmission</label>
                <select className="form-select" value={transmission} onChange={(e) => setTransmission(e.target.value)}>
                  {mappings?.transmission ? mappings.transmission.map(t => <option key={t} value={t}>{t}</option>) :
                    ['Automatic', 'Manual'].map(t => <option key={t} value={t}>{t}</option>)}
                </select>
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
              <div className="form-group">
                <label className="form-label" style={{ fontSize: '0.75rem' }}>Seller</label>
                <select className="form-select" value={sellerType} onChange={(e) => setSellerType(e.target.value)}>
                  {mappings?.seller_type ? mappings.seller_type.map(s => <option key={s} value={s}>{s}</option>) :
                    ['Dealer', 'Individual', 'Trustmark Dealer'].map(s => <option key={s} value={s}>{s}</option>)}
                </select>
              </div>

              <div className="form-group">
                <label className="form-label" style={{ fontSize: '0.75rem' }}>Owner</label>
                <select className="form-select" value={owner} onChange={(e) => setOwner(e.target.value)}>
                  {mappings?.owner ? mappings.owner.map(o => <option key={o} value={o}>{o}</option>) :
                    ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'].map(o => <option key={o} value={o}>{o}</option>)}
                </select>
              </div>
            </div>

            <button onClick={() => generateInsights()} className="btn btn-primary" disabled={loading} style={{ height: '44px', width: '100%', marginTop: '0.5rem' }}>
              {loading ? 'Consulting Core AI...' : 'Request AI Advisory'}
            </button>
          </div>
        </div>

        {/* AI Sentiment Score Card */}
        <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', textAlign: 'center', padding: '2rem' }}>
          {loading ? (
            <div className="flex-center" style={{ flexDirection: 'column', gap: '1rem' }}>
              <div className="loading-spinner"></div>
              <p style={{ color: 'var(--color-text-secondary)', fontWeight: 600 }}>Analyzing market logs...</p>
            </div>
          ) : insights ? (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1.25rem', width: '100%' }}>
              <span className="price-title">AI Value Retention Index</span>
              
              {/* Score circle */}
              <div 
                style={{ 
                  width: '130px', 
                  height: '130px', 
                  borderRadius: '50%', 
                  border: `6px solid ${getScoreColor(insights.score)}`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  boxShadow: `0 0 20px rgba(99, 102, 241, 0.05)`,
                  background: 'rgba(0,0,0,0.2)',
                  position: 'relative'
                }}
              >
                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                  <span style={{ fontSize: '2.5rem', fontWeight: 800, fontFamily: 'var(--font-secondary)', color: 'var(--color-text-primary)' }}>
                    {insights.score}%
                  </span>
                </div>
              </div>

              <div>
                <h3 className="font-secondary" style={{ fontWeight: 800, fontSize: '1.4rem', color: getScoreColor(insights.score) }}>
                  {insights.status}
                </h3>
                <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.8rem', maxWidth: '300px', margin: '0.35rem auto 0', lineHeight: 1.4 }}>
                  Calculated by weighing vehicular wear rates against model-year depreciation matrices.
                </p>
              </div>
            </div>
          ) : (
            <div style={{ color: 'var(--color-text-muted)', display: 'flex', flexDirection: 'column', gap: '0.75rem', alignItems: 'center' }}>
              <span style={{ fontSize: '3rem' }}>🧠</span>
              <h4 style={{ fontWeight: 600, color: 'var(--color-text-secondary)' }}>AI Advisory Dashboard</h4>
              <p style={{ fontSize: '0.8rem', maxWidth: '280px', lineHeight: 1.4 }}>
                Enter the car attributes or load a prediction to generate a comprehensive AI evaluation report.
              </p>
            </div>
          )}
        </div>

      </div>

      {/* Detail Analysis: Pros, Cons, and Projection */}
      {insights && !loading && (
        <div className="grid-cols-2" style={{ gap: '2rem' }}>
          
          {/* Pros and Cons Card */}
          <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.25rem' }}>Vehicular Value Factors</h3>
            
            {/* Pros */}
            <div>
              <h4 style={{ fontSize: '0.9rem', color: 'var(--success-color)', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.35rem', marginBottom: '0.75rem' }}>
                <span>✓</span> Value Support Factors
              </h4>
              <ul style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', paddingLeft: '0.5rem', listStyle: 'none' }}>
                {insights.pros.map((p, idx) => (
                  <li key={idx} style={{ fontSize: '0.8rem', color: 'var(--color-text-secondary)', lineHeight: 1.4, paddingLeft: '0.75rem', borderLeft: '2px solid var(--success-color)' }}>
                    {p}
                  </li>
                ))}
                {insights.pros.length === 0 && <li style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>No major value support factors identified.</li>}
              </ul>
            </div>

            {/* Cons */}
            <div>
              <h4 style={{ fontSize: '0.9rem', color: 'var(--danger-color)', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.35rem', marginBottom: '0.75rem' }}>
                <span>⚠</span> Depreciation Accelerators
              </h4>
              <ul style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', paddingLeft: '0.5rem', listStyle: 'none' }}>
                {insights.cons.map((c, idx) => (
                  <li key={idx} style={{ fontSize: '0.8rem', color: 'var(--color-text-secondary)', lineHeight: 1.4, paddingLeft: '0.75rem', borderLeft: '2px solid var(--danger-color)' }}>
                    {c}
                  </li>
                ))}
                {insights.cons.length === 0 && <li style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>No major depreciation accelerators identified.</li>}
              </ul>
            </div>
          </div>

          {/* AI Q&A Consult Area */}
          <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            <div>
              <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.25rem' }}>AI Consultant Chat</h3>
              <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem' }}>Select a tailored analytical question below to query the model:</p>
            </div>

            {/* Questions Grid */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {insights.qna.map((item, idx) => (
                <button
                  key={idx}
                  onClick={() => handleAskQuestion(idx, item)}
                  style={{
                    textAlign: 'left',
                    padding: '0.85rem 1rem',
                    borderRadius: '10px',
                    border: '1px solid var(--border-color)',
                    background: selectedQuestion === idx ? 'var(--primary-gradient)' : 'rgba(0,0,0,0.15)',
                    color: selectedQuestion === idx ? 'white' : 'var(--color-text-primary)',
                    fontWeight: 600,
                    fontSize: '0.85rem',
                    cursor: 'pointer',
                    transition: 'all 0.2s ease'
                  }}
                >
                  💬 {item.q}
                </button>
              ))}
            </div>

            {/* Chat Response Area */}
            <div 
              style={{ 
                flexGrow: 1, 
                minHeight: '120px', 
                backgroundColor: 'rgba(0,0,0,0.25)', 
                border: '1px solid var(--border-color)', 
                borderRadius: '10px', 
                padding: '1.25rem',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}
            >
              {answerLoading ? (
                <div className="flex-center" style={{ flexDirection: 'column', gap: '0.5rem' }}>
                  <div className="loading-spinner" style={{ width: '24px', height: '24px', borderWidth: '2px' }}></div>
                  <span style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>AI is formulating response...</span>
                </div>
              ) : answer ? (
                <div style={{ width: '100%' }}>
                  <span style={{ fontSize: '0.7rem', textTransform: 'uppercase', color: 'var(--primary-color)', fontWeight: 800, display: 'block', marginBottom: '0.4rem' }}>AI Advisor Reply</span>
                  <p style={{ fontSize: '0.85rem', color: 'var(--color-text-primary)', lineHeight: 1.5 }}>
                    {answer}
                  </p>
                </div>
              ) : (
                <span style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)', textAlign: 'center' }}>
                  Click one of the consult questions above to receive AI insights.
                </span>
              )}
            </div>
          </div>

        </div>
      )}

      {/* 5-Year Depreciation Projection SVG Curve */}
      {insights && !loading && (
        <div className="glass-card">
          <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.2rem' }}>5-Year Valuation Decay Forecast</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem', marginBottom: '1rem' }}>AI projected residual value over the next 5 calendar years</p>
          
          <div className="chart-container" style={{ height: '220px' }}>
            <svg viewBox="0 0 500 150" className="svg-chart">
              {/* Grid lines */}
              <line x1="30" y1="20" x2="470" y2="20" stroke="var(--border-color)" strokeWidth="0.5" />
              <line x1="30" y1="70" x2="470" y2="70" stroke="var(--border-color)" strokeWidth="0.5" />
              <line x1="30" y1="120" x2="470" y2="120" stroke="var(--color-text-muted)" strokeWidth="1" />
              
              {/* Draw curve coordinates */}
              {(() => {
                const width = 500;
                const height = 150;
                const padding = 35;
                
                const maxVal = Math.max(...insights.projection.map(p => p.value)) * 1.1 || 1;
                const minVal = 0;
                
                const coords = insights.projection.map((d, index) => {
                  const x = padding + (index / (insights.projection.length - 1)) * (width - 2 * padding);
                  const y = height - padding - ((d.value - minVal) / (maxVal - minVal)) * (height - 2 * padding);
                  return `${x},${y}`;
                });
                
                const pointsStr = coords.join(' ');
                
                return (
                  <>
                    {/* Area fill under curve */}
                    <polygon 
                      points={`35,120 ${pointsStr} 465,120`} 
                      fill="rgba(99, 102, 241, 0.08)"
                    />
                    
                    {/* Path line */}
                    <polyline
                      fill="none"
                      stroke="var(--primary-color)"
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      points={pointsStr}
                    />

                    {/* Nodes */}
                    {insights.projection.map((d, i) => {
                      const x = padding + (i / (insights.projection.length - 1)) * (width - 2 * padding);
                      const y = height - padding - ((d.value - minVal) / (maxVal - minVal)) * (height - 2 * padding);
                      return (
                        <g key={i}>
                          <circle cx={x} cy={y} r="4" fill="var(--bg-app)" stroke="var(--primary-color)" strokeWidth="2" />
                          <text x={x} y={y - 10} fill="var(--color-text-primary)" fontSize="8" fontWeight="600" textAnchor="middle">
                            {formatInsightPrice(d.value)}
                          </text>
                          <text x={x} y="135" fill="var(--color-text-muted)" fontSize="8" textAnchor="middle">
                            {d.year}
                          </text>
                        </g>
                      );
                    })}
                  </>
                );
              })()}
            </svg>
          </div>
        </div>
      )}

    </div>
  );
};

export default AIAdvisor;
