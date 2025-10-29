# Weather Prediction System

A machine learning project using neural networks to predict next-day temperature based on current weather parameters.

## Input Parameters
- Temperature (°C)
- Humidity (%)
- Pressure (hPa)
- Wind Speed (m/s)
- Precipitation (mm)
- Cloud Cover (%)
- Visibility (km)

## Output
The model predicts the next-day temperature in degrees Celsius (°C).

## Project Structure
- `Weather_Prediction_NN.ipynb`: Jupyter notebook containing model development
- `app.py`: Streamlit web interface for predictions
- `weather_model.h5`: Trained neural network model
- `scaler_X.joblib`: StandardScaler for input features
- `scaler_y.joblib`: StandardScaler for output temperature
- `synthetic_weather.csv`: Training dataset

## Setup and Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py
```

## Model Details
- Type: Neural Network (implemented in TensorFlow/Keras)
- Input: Weather parameters (temperature, humidity, pressure, etc.)
- Output: Weather predictions
- Scalers: StandardScaler used for feature normalization

## Data
The project uses synthetic weather data (`synthetic_weather.csv`) for training and testing the model.

## Key Components
### Scalers
- **scaler_X.joblib**: StandardScaler for normalizing input features. Ensures all input features are on the same scale before feeding into the neural network. Contains mean and standard deviation from training data.
- **scaler_y.joblib**: StandardScaler for target variables. Transforms model predictions back to original scale.

### Model
- **weather_model.h5**: Trained neural network saved in HDF5 format containing:
  - Complete model architecture
  - Trained weights
  - Optimizer state

### Prediction Pipeline
1. Input data → scaler_X → normalized input
2. Normalized input → weather_model.h5 → normalized prediction
3. Normalized prediction → scaler_y → final prediction in original scale

## Usage
1. Open `Weather_Prediction_NN.ipynb` to view the model development process
2. Use the Streamlit app for making predictions:
   ```bash
   streamlit run app.py
   ```

## Dependencies
See `requirements.txt` for complete list of dependencies.

## Model Performance
- Input: 7 weather parameters
- Output: Next-day temperature prediction
- Accuracy: ±5°C (typical range)
- Temperature Range: -50°C to 50°C

## Prediction Guidelines
- **Normal Change:** ±10°C
- **Significant Change:** >±15°C
- **Extreme Change:** >±20°C

### Confidence Levels
- **High:** Temperature change within normal range
- **Medium:** Significant temperature change
- **Low:** Extreme temperature change

### Example Output
```
Input: 20.0°C
Predicted: 42.2°C (+22.2°C)
Confidence: Low (due to large temperature change)
```

### Example Prediction
```
Input: 20°C, 50% humidity, 1013 hPa
Output: 38.1°C (+18.1°C change)
```

### Interpretation
- Positive delta: Temperature increase expected
- Negative delta: Temperature decrease expected
- Typical daily variations: ±15°C