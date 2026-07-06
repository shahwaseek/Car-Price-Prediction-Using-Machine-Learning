# Stage 1: Build the React frontend using Vite
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

# Copy frontend configuration files
COPY frontend/package*.json ./

# Install npm dependencies
RUN npm install

# Copy frontend source files
COPY frontend/ ./

# Build the frontend production assets (outputs to frontend/dist)
RUN npm run build

# Stage 2: Create Python container for FastAPI backend and server
FROM python:3.10-slim
WORKDIR /app

# Install backend dependencies
COPY backend/requirements.txt ./backend/
RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy backend application source
COPY backend/ ./backend/

# Copy built frontend assets from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Copy dataset and machine learning model
COPY car_data.csv car_price_predictor_model.pkl ./

# Expose FastAPI port
EXPOSE 8000

# Set Python search path and run Uvicorn server
ENV PYTHONPATH=/app/backend
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
