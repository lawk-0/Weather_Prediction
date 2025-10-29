import streamlit as st
import numpy as np
import tensorflow as tf
from joblib import load
import pandas as pd

# Load the model and scalers
@st.cache_resource
def load_model():
    # Custom metrics function to match saved model
    def mse(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred))

    # Load model with updated custom_objects
    model = tf.keras.models.load_model('weather_model.h5', 
                                     custom_objects={
                                         'mse': mse,
                                         'mean_squared_error': mse
                                     })
    scaler_X = load('scaler_X.joblib')
    scaler_y = load('scaler_y.joblib')
    return model, scaler_X, scaler_y

def main():
    st.title('Weather Prediction System')
    
    try:
        # Load model and scalers
        model, scaler_X, scaler_y = load_model()
        
        # Create input fields
        st.subheader('Enter Weather Parameters')
        
        # Input fields with descriptive labels
        col1, col2 = st.columns(2)
        
        with col1:
            temperature = st.number_input('Temperature (°C)', 
                                        min_value=-50.0, 
                                        max_value=50.0, 
                                        value=20.0,
                                        help="Enter temperature between -50°C and 50°C")
            
            humidity = st.number_input('Humidity (%)', 
                                     min_value=0.0, 
                                     max_value=100.0, 
                                     value=50.0,
                                     help="Enter humidity percentage between 0 and 100")
        
        with col2:
            pressure = st.number_input('Pressure (hPa)', 
                                     min_value=900.0, 
                                     max_value=1100.0, 
                                     value=1013.0,
                                     help="Enter atmospheric pressure in hectopascals")
        
            wind_speed = st.number_input('Wind Speed (m/s)', 
                                     min_value=0.0, 
                                     max_value=50.0, 
                                     value=5.0,
                                     help="Enter wind speed in meters per second")
        
        # Additional inputs for extended model
        with col1:
            precipitation = st.number_input('Precipitation (mm)', 
                                         min_value=0.0, 
                                         max_value=100.0, 
                                         value=0.0,
                                         help="Enter precipitation amount in millimeters")
            
            cloud_cover = st.number_input('Cloud Cover (%)', 
                                       min_value=0.0, 
                                       max_value=100.0, 
                                       value=30.0,
                                       help="Enter cloud cover percentage between 0 and 100")
        
        with col2:
            visibility = st.number_input('Visibility (km)', 
                                     min_value=0.0, 
                                     max_value=20.0, 
                                     value=10.0,
                                     help="Enter visibility distance in kilometers")
        
        # Make prediction when button is clicked
        if st.button('Predict Weather', help="Click to generate prediction"):
            with st.spinner('Generating prediction...'):
                # Prepare input data
                input_data = np.array([[temperature, humidity, pressure, wind_speed, precipitation, cloud_cover, visibility]])
                
                # Scale input
                input_scaled = scaler_X.transform(input_data)
                
                # Make prediction
                prediction_scaled = model.predict(input_scaled, verbose=0)
                
                # Inverse transform prediction
                prediction = scaler_y.inverse_transform(prediction_scaled)
                
                # Display results
                st.subheader('Prediction Results')
                st.success('Prediction generated successfully!')
                
                # Display the single prediction value
                st.metric('Predicted Value', f"{prediction[0][0]:.2f}")
                
                # Optional: Display input parameters for reference
                st.subheader('Input Parameters')
                params = {
                    'Temperature': f"{temperature}°C",
                    'Humidity': f"{humidity}%",
                    'Pressure': f"{pressure} hPa",
                    'Wind Speed': f"{wind_speed} m/s",
                    'Precipitation': f"{precipitation} mm",
                    'Cloud Cover': f"{cloud_cover}%",
                    'Visibility': f"{visibility} km"
                }
                
                for param, value in params.items():
                    st.text(f"{param}: {value}")
            
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.error("Please check if model files exist in the correct location.")
        st.info("Required files: weather_model.h5, scaler_X.joblib, scaler_y.joblib")

if __name__ == '__main__':
    main()