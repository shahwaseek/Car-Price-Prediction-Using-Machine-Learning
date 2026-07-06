import React, { useState, useRef } from 'react';

const ModelHub = ({ activeModelInfo, onTrainModel, loading, apiBaseUrl }) => {
  const [dragActive, setDragActive] = useState(false);
  const [trainedMetrics, setTrainedMetrics] = useState(null);
  const [uploadError, setUploadError] = useState(null);
  const fileInputRef = useRef(null);

  const metrics = activeModelInfo?.metrics || {};

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = async (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      uploadFile(e.target.files[0]);
    }
  };

  const uploadFile = async (file) => {
    if (!file.name.endsWith('.csv')) {
      setUploadError("Invalid file type. Please upload a CSV dataset.");
      return;
    }
    
    setUploadError(null);
    try {
      const result = await onTrainModel(file);
      if (result && result.metrics) {
        setTrainedMetrics(result.metrics);
      }
    } catch (err) {
      setUploadError(err.message || "Failed to train model.");
    }
  };

  const formatNumber = (val) => {
    if (val === undefined || val === null) return 'N/A';
    return new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(val);
  };

  const formatINR = (val) => {
    if (val === undefined || val === null) return 'N/A';
    return new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(val);
  };

  const onButtonClick = () => {
    fileInputRef.current.click();
  };

  return (
    <div className="grid-cols-2" style={{ gap: '2rem', alignItems: 'stretch' }}>
      
      {/* Model Training & Drag Drop Column */}
      <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
        <div>
          <h3 className="font-secondary mb-1" style={{ fontWeight: 700, fontSize: '1.4rem' }}>Train Model</h3>
          <p className="color-text-secondary" style={{ fontSize: '0.85rem' }}>
            Upload a custom CSV car sales dataset to retrain the Random Forest model instantly.
          </p>
        </div>

        {/* Drag/Drop Box */}
        <div 
          className={`upload-zone ${dragActive ? 'dragging' : ''}`}
          onDragEnter={handleDrag}
          onDragOver={handleDrag}
          onDragLeave={handleDrag}
          onDrop={handleDrop}
          onClick={onButtonClick}
        >
          <input 
            ref={fileInputRef}
            type="file" 
            style={{ display: 'none' }} 
            accept=".csv"
            onChange={handleFileChange}
            disabled={loading}
          />
          {loading ? (
            <div className="flex-center" style={{ flexDirection: 'column', gap: '1rem' }}>
              <div className="loading-spinner"></div>
              <p style={{ fontWeight: 600 }}>Preprocessing data & growing Decision Trees...</p>
            </div>
          ) : (
            <>
              <div className="upload-icon">📁</div>
              <div>
                <p style={{ fontWeight: 600, fontSize: '0.95rem', marginBottom: '0.25rem' }}>
                  Drag and drop your dataset here
                </p>
                <p style={{ color: 'var(--color-text-muted)', fontSize: '0.8rem' }}>
                  or click to browse files (.csv)
                </p>
              </div>
            </>
          )}
        </div>

        {uploadError && (
          <div style={{ color: 'var(--danger-color)', fontSize: '0.85rem', fontWeight: 500, padding: '0.75rem', border: '1px solid rgba(244, 63, 94, 0.2)', backgroundColor: 'rgba(244, 63, 94, 0.05)', borderRadius: '8px' }}>
            ⚠️ {uploadError}
          </div>
        )}

        <div style={{ borderTop: '1px solid var(--border-color)', paddingTop: '1.5rem' }}>
          <h4 className="font-secondary mb-2" style={{ fontWeight: 700 }}>Export Model</h4>
          <p style={{ color: 'var(--color-text-secondary)', fontSize: '0.85rem', marginBottom: '1rem', lineHeight: 1.4 }}>
            Download the active model weights as a Python pickle (.pkl) file. You can load this file into any scikit-learn environment.
          </p>
          <a 
            href={`${apiBaseUrl}/api/download-model`} 
            download
            className="btn btn-outline"
            style={{ textDecoration: 'none', display: 'inline-flex', width: '100%' }}
          >
            📥 Download Pickle Model (.pkl)
          </a>
        </div>
      </div>

      {/* Model Performance Comparison Column */}
      <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
        <div>
          <h3 className="font-secondary mb-1" style={{ fontWeight: 700, fontSize: '1.4rem' }}>Evaluation Metrics</h3>
          <p className="color-text-secondary" style={{ fontSize: '0.85rem' }}>
            Assess performance statistics calculated on a 20% test-split validation set
          </p>
        </div>

        <table className="metrics-table">
          <thead>
            <tr>
              <th>Evaluation Metric</th>
              <th>Active Model</th>
              {trainedMetrics && <th>Newly Trained</th>}
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>
                <div>
                  <strong>R² Score (Accuracy)</strong>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)' }}>Proportion of variance explained (0 to 1)</div>
                </div>
              </td>
              <td>
                <span className="metric-badge badge-green">
                  {formatNumber(metrics.r2_score)}
                </span>
              </td>
              {trainedMetrics && (
                <td>
                  <span className="metric-badge badge-purple">
                    {formatNumber(trainedMetrics.r2_score)}
                  </span>
                </td>
              )}
            </tr>
            <tr>
              <td>
                <div>
                  <strong>MAE (Mean Absolute Error)</strong>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)' }}>Average absolute prediction deviation</div>
                </div>
              </td>
              <td style={{ fontWeight: 600 }}>{formatINR(metrics.mae)}</td>
              {trainedMetrics && <td style={{ fontWeight: 600, color: 'var(--primary-color)' }}>{formatINR(trainedMetrics.mae)}</td>}
            </tr>
            <tr>
              <td>
                <div>
                  <strong>RMSE (Root Mean Square Error)</strong>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)' }}>Standard deviation of the residuals</div>
                </div>
              </td>
              <td style={{ fontWeight: 600 }}>{formatINR(metrics.rmse)}</td>
              {trainedMetrics && <td style={{ fontWeight: 600, color: 'var(--primary-color)' }}>{formatINR(trainedMetrics.rmse)}</td>}
            </tr>
          </tbody>
        </table>

        <div className="glass-card" style={{ backgroundColor: 'rgba(255, 255, 255, 0.02)', padding: '1rem', border: '1px solid var(--border-color)', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          <h4 style={{ fontWeight: 700, fontSize: '0.9rem' }}>📊 Metric Interpretation Guide</h4>
          <ul style={{ listStyleType: 'none', display: 'flex', flexDirection: 'column', gap: '0.5rem', fontSize: '0.8rem', color: 'var(--color-text-secondary)', lineHeight: 1.4 }}>
            <li>
              ✨ <strong>R² Score:</strong> Closer to 1.0 is better. A score of 0.89 means 89% of the car price variations are accurately captured by the model features.
            </li>
            <li>
              ✨ <strong>MAE:</strong> In absolute currency values. Represents the average difference between the model's price prediction and the actual sales price.
            </li>
            <li>
              ✨ <strong>RMSE:</strong> Penalizes larger error gaps. Useful to measure how much the predictor deviates when it makes a rare, highly incorrect estimation.
            </li>
          </ul>
        </div>
      </div>

    </div>
  );
};

export default ModelHub;
