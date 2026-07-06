import React from 'react';

const Dashboard = ({ stats, loading, region, formatPrice, formatDistance }) => {
  if (loading || !stats) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
        <div className="grid-cols-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="glass-card stat-card skeleton" style={{ height: '90px' }}></div>
          ))}
        </div>
        <div className="grid-cols-2">
          <div className="glass-card skeleton" style={{ height: '380px' }}></div>
          <div className="glass-card skeleton" style={{ height: '380px' }}></div>
        </div>
      </div>
    );
  }

  const { summary, charts } = stats;
  const exchangeRate = 83.5;

  const convertPriceVal = (price) => {
    return region === 'US' ? price / exchangeRate : price;
  };

  const formatShortNum = (val) => {
    if (region === 'US') {
      if (val >= 1000) return `$${(val / 1000).toFixed(0)}k`;
      return `$${val}`;
    } else {
      if (val >= 100000) return `${(val / 100000).toFixed(1)}L`;
      if (val >= 1000) return `${(val / 1000).toFixed(0)}k`;
      return `${val}`;
    }
  };

  // 1. Line Chart Calculations (Price Trend by Year)
  const lineData = charts.price_by_year || [];
  const years = lineData.map(d => d.year);
  const minYear = Math.min(...years) || 2000;
  const maxYear = Math.max(...years) || 2024;
  
  const convertedLineData = lineData.map(d => ({
    year: d.year,
    avg_price: convertPriceVal(d.avg_price)
  }));
  
  const prices = convertedLineData.map(d => d.avg_price);
  const minPrice = 0; // Baseline at 0
  const maxPrice = Math.max(...prices) * 1.1 || 10000;

  const getSvgCoordinates = () => {
    if (convertedLineData.length === 0) return '';
    const width = 500;
    const height = 200;
    const padding = 35;

    return convertedLineData.map((d, index) => {
      const x = padding + (index / (convertedLineData.length - 1)) * (width - 2 * padding);
      const y = height - padding - ((d.avg_price - minPrice) / (maxPrice - minPrice)) * (height - 2 * padding);
      return `${x},${y}`;
    }).join(' ');
  };

  const linePoints = getSvgCoordinates();

  // 2. Bar Chart Calculations (Avg Price by Fuel Type)
  const fuelStats = charts.fuel_stats || [];
  const fuelMaxPrice = Math.max(...fuelStats.map(f => convertPriceVal(f.avg_price))) || 1;

  // 3. Horizontal Bar Chart (Transmission Comparison)
  const transStats = charts.transmission_stats || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      
      {/* KPI Cards Grid */}
      <div className="grid-cols-4">
        
        <div className="glass-card stat-card">
          <div className="stat-icon">📊</div>
          <div className="stat-info">
            <span className="stat-label">Total Records</span>
            <span className="stat-value">{new Intl.NumberFormat(region === 'US' ? 'en-US' : 'en-IN').format(summary.total_records)}</span>
          </div>
        </div>

        <div className="glass-card stat-card">
          <div className="stat-icon">💰</div>
          <div className="stat-info">
            <span className="stat-label">Avg Selling Price</span>
            <span className="stat-value" style={{ fontSize: '1.25rem' }}>{formatPrice(summary.avg_price)}</span>
          </div>
        </div>

        <div className="glass-card stat-card">
          <div className="stat-icon">🚗</div>
          <div className="stat-info">
            <span className="stat-label">Avg Usage</span>
            <span className="stat-value" style={{ fontSize: '1.2rem' }}>{formatDistance(summary.avg_km)}</span>
          </div>
        </div>

        <div className="glass-card stat-card">
          <div className="stat-icon">🔥</div>
          <div className="stat-info">
            <span className="stat-label">Top Fuel Type</span>
            <span className="stat-value">{summary.top_fuel}</span>
          </div>
        </div>

      </div>

      {/* Main Charts Row */}
      <div className="grid-cols-2">
        
        {/* Trend by Year Line Chart */}
        <div className="glass-card">
          <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.2rem' }}>Historical Price Trends ({region === 'IN' ? 'INR' : 'USD'})</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem' }}>Average selling price over vehicle manufacturing years</p>
          
          <div className="chart-container">
            {convertedLineData.length > 0 ? (
              <svg viewBox="0 0 500 200" className="svg-chart">
                <defs>
                  <linearGradient id="lineGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="var(--primary-color)" stopOpacity="0.4" />
                    <stop offset="100%" stopColor="var(--primary-color)" stopOpacity="0.0" />
                  </linearGradient>
                </defs>
                {/* Grid Lines */}
                <line x1="35" y1="30" x2="470" y2="30" stroke="var(--border-color)" strokeWidth="0.5" />
                <line x1="35" y1="85" x2="470" y2="85" stroke="var(--border-color)" strokeWidth="0.5" />
                <line x1="35" y1="140" x2="470" y2="140" stroke="var(--border-color)" strokeWidth="0.5" />
                <line x1="35" y1="170" x2="470" y2="170" stroke="var(--color-text-muted)" strokeWidth="1" />
                
                {/* Area under the line */}
                {linePoints && (
                  <polygon
                    points={`35,170 ${linePoints} 470,170`}
                    fill="url(#lineGrad)"
                  />
                )}
                
                {/* Trend line */}
                {linePoints && (
                  <polyline
                    fill="none"
                    stroke="var(--primary-gradient)"
                    strokeWidth="3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    points={linePoints}
                    style={{ filter: 'drop-shadow(0px 4px 6px rgba(168, 85, 247, 0.3))' }}
                  />
                )}
                
                {/* Data Points */}
                {convertedLineData.map((d, i) => {
                  const width = 500;
                  const height = 200;
                  const padding = 35;
                  const x = padding + (i / (convertedLineData.length - 1)) * (width - 2 * padding);
                  const y = height - padding - ((d.avg_price - minPrice) / (maxPrice - minPrice)) * (height - 2 * padding);
                  
                  return (
                    <g key={i} className="chart-dot-group">
                      <circle
                        cx={x}
                        cy={y}
                        r="4"
                        fill="var(--bg-app)"
                        stroke="#a855f7"
                        strokeWidth="2"
                      />
                      <title>{d.year}: {region === 'IN' ? formatPrice(d.avg_price) : formatPrice(d.avg_price * exchangeRate)}</title>
                    </g>
                  );
                })}
                
                {/* Axis Labels */}
                <text x="35" y="185" fill="var(--color-text-muted)" fontSize="8">{minYear}</text>
                <text x="250" y="185" fill="var(--color-text-muted)" fontSize="8" textAnchor="middle">{Math.round((minYear + maxYear) / 2)}</text>
                <text x="470" y="185" fill="var(--color-text-muted)" fontSize="8" textAnchor="end">{maxYear}</text>
                
                <text x="30" y="35" fill="var(--color-text-muted)" fontSize="8" textAnchor="end">{formatShortNum(maxPrice)}</text>
                <text x="30" y="100" fill="var(--color-text-muted)" fontSize="8" textAnchor="end">{formatShortNum(maxPrice / 2)}</text>
                <text x="30" y="170" fill="var(--color-text-muted)" fontSize="8" textAnchor="end">0</text>
              </svg>
            ) : (
              <div className="flex-center" style={{ height: '100%' }}>No data available</div>
            )}
          </div>
        </div>

        {/* Avg Price by Fuel Type Bar Chart */}
        <div className="glass-card">
          <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.2rem' }}>Price & Volume by Fuel Type</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem' }}>Average selling price and total car count per fuel category</p>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', marginTop: '1.5rem' }}>
            {fuelStats.map((f, idx) => {
              const convertedVal = convertPriceVal(f.avg_price);
              const pct = (convertedVal / fuelMaxPrice) * 100;
              return (
                <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                  <div className="flex-between" style={{ fontSize: '0.9rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <strong style={{ fontWeight: 600 }}>{f.fuel}</strong>
                      <span className="badge-info">{f.count} cars</span>
                    </div>
                    <span style={{ fontWeight: 600, color: 'var(--success-color)' }}>{formatPrice(f.avg_price)}</span>
                  </div>
                  <div style={{ height: '8px', width: '100%', backgroundColor: 'var(--border-color)', borderRadius: '4px', overflow: 'hidden' }}>
                    <div 
                      style={{ 
                        height: '100%', 
                        width: `${pct}%`, 
                        background: 'linear-gradient(90deg, #10b981 0%, #34d399 100%)',
                        borderRadius: '4px',
                        transition: 'width 1s ease'
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

      </div>

      {/* Additional Stats Grid */}
      <div className="grid-cols-2">
        
        {/* Transmission comparison */}
        <div className="glass-card">
          <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.2rem' }}>Transmission Comparison</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem' }}>Comparing price differences between transmission configurations</p>
          
          <div style={{ display: 'flex', gap: '2rem', marginTop: '2.5rem', justifyContent: 'space-around' }}>
            {transStats.map((t, idx) => (
              <div 
                key={idx} 
                className="glass-card" 
                style={{ 
                  flex: 1, 
                  textAlign: 'center', 
                  background: 'rgba(255, 255, 255, 0.02)',
                  border: '1px solid var(--border-color)',
                  padding: '1.5rem',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.5rem'
                }}
              >
                <div style={{ fontSize: '2rem' }}>{t.transmission === 'Automatic' ? '⚙️' : '🕹️'}</div>
                <h4 style={{ fontWeight: 700, textTransform: 'uppercase', fontSize: '0.9rem', color: 'var(--color-text-secondary)' }}>
                  {t.transmission}
                </h4>
                <div style={{ fontSize: '1.5rem', fontWeight: 800, color: 'var(--primary-color)' }}>
                  {formatPrice(t.avg_price)}
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>
                  {t.count} vehicles in dataset
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Ownership Depreciation Trends */}
        <div className="glass-card">
          <h3 className="font-secondary" style={{ fontWeight: 700, fontSize: '1.2rem' }}>Depreciation by Ownership Level</h3>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem' }}>Average car value as it shifts to secondary owners</p>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', marginTop: '1.5rem' }}>
            {(charts.owner_stats || []).map((o, idx) => {
              const maxVal = Math.max(...(charts.owner_stats || []).map(x => convertPriceVal(x.avg_price))) || 1;
              const convertedVal = convertPriceVal(o.avg_price);
              const widthPct = (convertedVal / maxVal) * 100;
              return (
                <div key={idx} style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                  <div style={{ width: '150px', fontSize: '0.85rem', fontWeight: 500, color: 'var(--color-text-secondary)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {o.owner}
                  </div>
                  <div style={{ flexGrow: 1, height: '14px', backgroundColor: 'var(--border-color)', borderRadius: '7px', position: 'relative', overflow: 'hidden' }}>
                    <div 
                      style={{ 
                        height: '100%', 
                        width: `${widthPct}%`, 
                        background: 'var(--primary-gradient)',
                        borderRadius: '7px',
                        transition: 'width 1s ease'
                      }}
                    />
                  </div>
                  <div style={{ width: '90px', textAlign: 'right', fontSize: '0.85rem', fontWeight: 600 }}>
                    {formatShortNum(convertedVal)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

      </div>

    </div>
  );
};

export default Dashboard;
