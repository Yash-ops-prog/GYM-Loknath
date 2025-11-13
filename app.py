
import flask
import pandas as pd
import pickle

# Initialize the Flask app
app = flask.Flask(__name__)

# Load the trained model
try:
    with open('linear_regression_model.pkl', 'rb') as file:
        model = pickle.load(file)
    print("Model 'linear_regression_model.pkl' loaded successfully.")
except FileNotFoundError:
    print("Error: 'linear_regression_model.pkl' not found. Please ensure it's in the same directory.")
    model = None # Handle case where model isn't loaded

@app.route('/')
def home():
    return "<h1>Welcome to the Calories Burned Prediction API!</h1><p>Use the /predict endpoint to get predictions.</p>"

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return flask.jsonify({'error': 'Model not loaded.'}), 500

    data = flask.request.get_json(force=True)

    # Ensure the input data matches the model's expected features
    # Assuming the input JSON is a dictionary where keys are column names
    # and values are the corresponding data points for a single prediction.
    # For multiple predictions, data should be a list of such dictionaries.

    # Convert the input data to a DataFrame
    try:
        # If input is a list of dicts (multiple predictions)
        if isinstance(data, list):
            input_df = pd.DataFrame(data)
        # If input is a single dict (one prediction)
        else:
            input_df = pd.DataFrame([data])
            
        # Ensure columns are in the same order as during training if possible
        # This assumes X is available from the notebook state or columns are known
        # For demonstration, we'll try to reorder based on current X (if available)
        # In a real deployment, you'd define the expected feature order explicitly.
        expected_columns = ['Age', 'Gender', 'Weight (kg)', 'Height (m)', 'Max_Heart_Rate', 
                            'Avg_Heart_Rate', 'Resting_Heart_Rate', 'Session_Duration (hours)', 
                            'Workout_Type', 'Fat_Percentage', 'Water_Intake (liters)', 
                            'Workout_Frequency (days/week)', 'Experience_Level', 'BMI']
        
        # Check if all expected columns are in the input data
        if not all(col in input_df.columns for col in expected_columns):
            missing_cols = [col for col in expected_columns if col not in input_df.columns]
            return flask.jsonify({'error': f'Missing expected features: {missing_cols}'}), 400

        input_df = input_df[expected_columns]

        predictions = model.predict(input_df)
        # Convert predictions to a list for JSON serialization
        return flask.jsonify({'predictions': predictions.tolist()})

    except Exception as e:
        return flask.jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Run the Flask app
    # In a production environment, use a more robust WSGI server like Gunicorn or uWSGI
    app.run(host='0.0.0.0', port=5000)
