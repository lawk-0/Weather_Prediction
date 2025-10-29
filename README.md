# Weather Prediction Neural Network

A machine learning project that uses neural networks to predict weather parameters based on historical weather data.

## Project Structure
- `Weather_Prediction_NN.ipynb`: Main Jupyter notebook containing the model development and training
- `weather_model.h5`: Trained neural network model
- `scaler_X.joblib`: StandardScaler for input features
- `scaler_y.joblib`: StandardScaler for target variables
- `synthetic_weather.csv`: Dataset containing weather parameters
- `app.py`: Streamlit web application for model deployment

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