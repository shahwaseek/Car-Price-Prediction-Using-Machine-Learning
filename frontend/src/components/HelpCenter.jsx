import React, { useState, useEffect } from 'react';

const HelpCenter = ({ region, formatPrice }) => {
  // Simulator State (calibrated dynamically depending on region)
  const [purchasePrice, setPurchasePrice] = useState(800000);
  const [years, setYears] = useState(3);
  const [mileagePerYear, setMileagePerYear] = useState(15000);

  // Sync state values when region switches
  useEffect(() => {
    if (region === 'US') {
      // Calibrate purchase price and mileage to standard US values
      setPurchasePrice(12000); // e.g. $12,000 USD
      setMileagePerYear(10000); // 10,000 miles/yr
    } else {
      // Calibrate to standard India values
      setPurchasePrice(800000); // ₹8,00,000 INR
      setMileagePerYear(15000); // 15,000 km/yr
    }
  }, [region]);

  // FAQ Expand state
  const [expandedFaq, setExpandedFaq] = useState(0);

  // Depreciation Calculation formula:
  // Base depreciation is 15% in year 1, 10% in subsequent years.
  // Mileage penalty:
  // - IN: +1% depreciation per 5,000 km over 10,000 km/year.
  // - US: +1% depreciation per 3,000 miles over 6,000 miles/year.
  const calculateCurrentValue = () => {
    let value = purchasePrice;
    const threshold = region === 'US' ? 6000 : 10000;
    const divisor = region === 'US' ? 3000 : 5000;
    
    // Yearly compounding depreciation
    for (let i = 1; i <= years; i++) {
      let depRate = i === 1 ? 0.15 : 0.10; // Year 1 is 15%, then 10%
      
      if (mileagePerYear > threshold) {
        const excess = mileagePerYear - threshold;
        depRate += (excess / divisor) * 0.01;
      }
      
      value = value * (1 - depRate);
    }
    
    return Math.max(value, purchasePrice * 0.15); // Floor at 15% of original purchase price
  };

  const currentValue = calculateCurrentValue();
  const totalDepreciation = purchasePrice - currentValue;
  const depPercentage = (totalDepreciation / purchasePrice) * 100;

  const faqs = [
    {
      q: "How does the region calibration between India and US work?",
      a: "Our app detects your selected market region at the top bar. In India (INR) mode, all analytics, sliders, and price predictions operate in Indian Rupees (₹) and Kilometers (KM). In US (USD) mode, the app dynamically converts all odometer metrics to Miles, adjusts slider thresholds for American driving behaviors, and translates the underlying ML model predictions using current currency exchange index rates (e.g. $1 = ₹83.5)."
    },
    {
      q: "How does the Random Forest Regressor predict car prices?",
      a: "Random Forest is an ensemble machine learning algorithm that builds multiple 'decision trees' during training. Each decision tree evaluates a subset of features (like Year, KM Driven, Fuel) and outputs a price. The final predicted price is the average of the predictions from all 100 trees combined. This averaging improves performance and prevents overfitting compared to a single decision tree."
    },
    {
      q: "What variables affect the car price the most?",
      a: "Historically, the manufacturing Year (age of the vehicle) has the highest impact on a car's resale value, followed closely by the Kilometers Driven. Categorical variables like Transmission (Automatic cars are generally priced higher due to convenience and manufacturing costs) and Fuel Type (Diesel cars often cost more than Petrol equivalent variants) also significantly dictate final pricing."
    },
    {
      q: "Why are categorical features represented as integers in the model?",
      a: "Machine Learning models operate on mathematical matrices and cannot directly interpret text labels like 'Petrol' or 'Individual'. In preprocessing, we map these text values to integer representations (e.g. Petrol -> 4, Diesel -> 1) using Label Encoding. Our FastAPI backend handles this mapping automatically behind the scenes so you don't have to input numbers!"
    },
    {
      q: "How can I improve my car's resale valuation?",
      a: "To maximize value retention: (1) Maintain documented dealership service logs, (2) Clean and detail the vehicle before inspections, (3) Sell individually instead of to dealers (dealers buy lower to cover overheads), and (4) Minimize unnecessary driving to keep mileage low, as crossing major benchmarks (e.g., 50,000 miles or 80,000 km) triggers steeper depreciation."
    }
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2.5rem' }}>
      
      {/* 1. Interactive Depreciation Simulator */}
      <div className="glass-card">
        <div className="mb-4">
          <h3 className="font-secondary mb-1" style={{ fontWeight: 700, fontSize: '1.4rem' }}>Resale Value & Depreciation Simulator</h3>
          <p className="color-text-secondary" style={{ fontSize: '0.85rem' }}>
            Simulate how your purchase price decays over time based on usage patterns and ownership duration.
          </p>
        </div>

        <div className="grid-cols-2" style={{ gap: '2rem', alignItems: 'center' }}>
          
          {/* Simulator Inputs */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            
            {/* Purchase Price Slider */}
            <div className="form-group">
              <div className="form-label">
                <span>Original Purchase Price</span>
                <span className="text-gradient" style={{ fontWeight: 700 }}>
                  {region === 'US' ? `$${purchasePrice.toLocaleString()}` : formatPrice(purchasePrice)}
                </span>
              </div>
              <input 
                type="range" 
                min={region === 'US' ? "3000" : "200000"} 
                max={region === 'US' ? "50000" : "3000000"} 
                step={region === 'US' ? "500" : "50000"}
                value={purchasePrice}
                onChange={(e) => setPurchasePrice(parseInt(e.target.value))}
                className="range-slider"
              />
            </div>

            {/* Years of Ownership Slider */}
            <div className="form-group">
              <div className="form-label">
                <span>Years of Ownership</span>
                <span className="text-gradient" style={{ fontWeight: 700 }}>{years} {years === 1 ? 'Year' : 'Years'}</span>
              </div>
              <input 
                type="range" 
                min="1" 
                max="15" 
                value={years}
                onChange={(e) => setYears(parseInt(e.target.value))}
                className="range-slider"
              />
            </div>

            {/* Odometer usage per year Slider */}
            <div className="form-group">
              <div className="form-label">
                <span>Average Usage / Year</span>
                <span className="text-gradient" style={{ fontWeight: 700 }}>
                  {mileagePerYear.toLocaleString()} {region === 'US' ? 'miles/yr' : 'km/yr'}
                </span>
              </div>
              <input 
                type="range" 
                min={region === 'US' ? "1000" : "2000"} 
                max={region === 'US' ? "30000" : "50000"} 
                step="1000"
                value={mileagePerYear}
                onChange={(e) => setMileagePerYear(parseInt(e.target.value))}
                className="range-slider"
              />
            </div>

          </div>

          {/* Simulator Outputs */}
          <div className="glass-card" style={{ background: 'rgba(255, 255, 255, 0.01)', border: '1px solid var(--border-color)', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            
            <div className="flex-between">
              <span style={{ color: 'var(--color-text-secondary)', fontSize: '0.9rem' }}>Estimated Resale Value:</span>
              <strong style={{ fontSize: '1.5rem', color: 'var(--success-color)' }}>
                {region === 'US' ? `$${Math.round(currentValue).toLocaleString()}` : formatPrice(currentValue)}
              </strong>
            </div>

            <div className="flex-between">
              <span style={{ color: 'var(--color-text-secondary)', fontSize: '0.9rem' }}>Total Value Lost:</span>
              <strong style={{ fontSize: '1.25rem', color: 'var(--danger-color)' }}>
                {region === 'US' ? `$${Math.round(totalDepreciation).toLocaleString()}` : formatPrice(totalDepreciation)}
              </strong>
            </div>

            <div style={{ margin: '0.5rem 0' }}>
              <div className="flex-between mb-1" style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>
                <span>Depreciation Level</span>
                <span>{depPercentage.toFixed(1)}% Lost</span>
              </div>
              <div style={{ height: '8px', backgroundColor: 'var(--border-color)', borderRadius: '4px', overflow: 'hidden' }}>
                <div 
                  style={{ 
                    height: '100%', 
                    width: `${depPercentage}%`, 
                    background: 'var(--danger-gradient)',
                    borderRadius: '4px' 
                  }}
                />
              </div>
            </div>

            <div style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)', lineHeight: 1.4, backgroundColor: 'rgba(0, 0, 0, 0.1)', padding: '0.75rem', borderRadius: '8px' }}>
              ℹ️ <strong>Analysis:</strong> By driving less than {region === 'US' ? '6,000 miles' : '10,000 km'} per year, you could increase your final resale valuation by approximately 5% to 8% compared to standard high-wear driving patterns.
            </div>

          </div>

        </div>
      </div>

      {/* 2. Value Maximization Tips & FAQ Accordion */}
      <div className="grid-cols-2" style={{ gap: '2rem' }}>
        
        {/* FAQ Area */}
        <div className="glass-card">
          <h3 className="font-secondary mb-3" style={{ fontWeight: 700, fontSize: '1.25rem' }}>Frequently Asked Questions</h3>
          
          <div className="faq-list">
            {faqs.map((faq, idx) => {
              const isExpanded = expandedFaq === idx;
              return (
                <div key={idx} className="faq-item">
                  <div 
                    className="faq-question" 
                    onClick={() => setExpandedFaq(isExpanded ? -1 : idx)}
                  >
                    <span>{faq.q}</span>
                    <span>{isExpanded ? '−' : '+'}</span>
                  </div>
                  {isExpanded && (
                    <div className="faq-answer">
                      {faq.a}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Resale Checklist */}
        <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.25rem' }}>Valuation Optimization Checklist</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem' }}>Step-by-step measures to preserve your automobile's monetary value</p>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', marginTop: '0.5rem' }}>
            <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
              <span style={{ fontSize: '1.2rem', color: 'var(--success-color)' }}>✓</span>
              <div>
                <strong style={{ fontSize: '0.9rem' }}>Maintain Dealer Service History</strong>
                <p style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)', marginTop: '0.15rem' }}>Fully stamped records can retain up to 12% more resale price compared to unrecorded home maintenance.</p>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
              <span style={{ fontSize: '1.2rem', color: 'var(--success-color)' }}>✓</span>
              <div>
                <strong style={{ fontSize: '0.9rem' }}>Address Minor Body Flaws First</strong>
                <p style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)', marginTop: '0.15rem' }}>Repairing minor scratches or dents before selling typically yields a 2.5x return on the repair investment.</p>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
              <span style={{ fontSize: '1.2rem', color: 'var(--success-color)' }}>✓</span>
              <div>
                <strong style={{ fontSize: '0.9rem' }}>Professional Deep Detailing</strong>
                <p style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)', marginTop: '0.15rem' }}>A professional interior clean improves immediate sensory impressions, prompting buyers to offer higher margins.</p>
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
              <span style={{ fontSize: '1.2rem', color: 'var(--success-color)' }}>✓</span>
              <div>
                <strong style={{ fontSize: '0.9rem' }}>Target Direct Individual Buyers</strong>
                <p style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)', marginTop: '0.15rem' }}>Selling to individual customers generally nets 15% to 20% more value than selling to auto-dealers who buy at wholesale rates.</p>
              </div>
            </div>
          </div>
        </div>

      </div>

    </div>
  );
};

export default HelpCenter;
