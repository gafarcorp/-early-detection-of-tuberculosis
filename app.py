from flask import Flask, render_template, request, jsonify, send_from_directory
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import numpy as np
from PIL import Image
import io
import base64
import os
import json
from datetime import datetime
import cv2
from werkzeug.utils import secure_filename

# Import our custom modules
from data_preprocessing import TBDataPreprocessor
from model_architecture import TBDetectionModel
from model_evaluation import TBModelEvaluator

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Global variables for model and preprocessor
model = None
data_preprocessor = None
model_evaluator = None

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the trained model"""
    global model, data_preprocessor, model_evaluator
    
    try:
        # Initialize preprocessor
        data_preprocessor = TBDataPreprocessor(
            img_size=(128, 128)
        )
        
        # Load the best model
        model_path = 'results/TB_Detection_Model/final_model.h5'
        alternative_model_path = 'tuberculosis_model.h5'
        
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            print("Model loaded successfully from results/TB_Detection_Model/final_model.h5!")
        elif os.path.exists(alternative_model_path):
            model = tf.keras.models.load_model(alternative_model_path)
            print("Model loaded successfully from tuberculosis_model.h5!")
        else:
            # Create a default model if no trained model exists
            print("No trained model found. Creating default model...")
            # Create simple model to match training architecture
            model = Sequential([
                Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Flatten(),
                Dense(128, activation='relu'),
                Dense(2, activation='softmax')  # 2 classes: Normal and Tuberculosis
            ])
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        # Initialize model evaluator
        model_evaluator = TBModelEvaluator(model, "TB_Detection_Web")
        
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    try:
        # Load and preprocess image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        
        # Resize to target size (128x128 to match training)
        image = cv2.resize(image, (128, 128))
        
        # Normalize
        image = image.astype('float32') / 255.0
        
        # Add batch and channel dimensions
        image = np.expand_dims(image, axis=0)  # Add batch dimension
        image = np.expand_dims(image, axis=-1)  # Add channel dimension
        
        return image
    except Exception as e:
        print(f"Error preprocessing image: {str(e)}")
        return None

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and allowed_file(file.filename):
            # Save uploaded file
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Preprocess image
            processed_image = preprocess_image(filepath)
            
            if processed_image is None:
                return jsonify({'error': 'Failed to process image'}), 500
            
            # Make prediction
            prediction = model.predict(processed_image)
            threshold = 0.5  # Default threshold
            
            # Handle 2-class output: [probability_normal, probability_tuberculosis]
            if len(prediction[0]) == 2:  # Softmax output with 2 classes
                prob_normal = float(prediction[0][0])
                prob_tuberculosis = float(prediction[0][1])
                predicted_class = "Tuberculosis" if prob_tuberculosis > prob_normal else "Normal"
                confidence = max(prob_normal, prob_tuberculosis)
                probability = prob_tuberculosis  # Use tuberculosis probability for consistency
            else:  # Single output (sigmoid)
                probability = float(prediction[0][0])
                predicted_class = "Tuberculosis" if probability >= threshold else "Normal"
                confidence = probability if predicted_class == "Tuberculosis" else 1 - probability
            
            # Create result
            result = {
                'filename': filename,
                'predicted_class': predicted_class,
                'probability': probability,
                'confidence': confidence,
                'threshold': threshold,
                'timestamp': datetime.now().isoformat(),
                'recommendation': get_recommendation(predicted_class, confidence),
                'image_url': f"/uploads/{filename}"
            }
            
            # Save result to file
            result_file = os.path.join(app.config['RESULTS_FOLDER'], f"{timestamp}_result.json")
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2)
            
            # Convert image to base64 for display
            with open(filepath, 'rb') as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            
            result['image_base64'] = img_base64
            
            return jsonify(result)
        
        else:
            return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

def get_recommendation(predicted_class, confidence):
    """Get medical recommendation based on prediction"""
    
    if predicted_class == "Tuberculosis" and confidence >= 0.8:
        return "High probability of Tuberculosis detected. Immediate medical consultation and further diagnostic tests (sputum test, chest X-ray, CT scan) are strongly recommended."
    elif predicted_class == "Tuberculosis" and confidence >= 0.6:
        return "Moderate probability of Tuberculosis detected. Medical consultation recommended for further evaluation and diagnostic confirmation."
    elif predicted_class == "Tuberculosis":
        return "Low probability of Tuberculosis detected. Consider medical consultation for additional evaluation if symptoms persist."
    else:
        return "Normal chest X-ray appearance. Continue routine healthcare monitoring. Consult a doctor if respiratory symptoms develop."

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files uploaded'}), 400
        
        files = request.files.getlist('files')
        
        if len(files) == 0:
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for i, file in enumerate(files):
            if file and allowed_file(file.filename):
                try:
                    # Save uploaded file
                    original_filename = secure_filename(file.filename)
                    filename = f"{timestamp}_{i}_{original_filename}"
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)
                    
                    # Preprocess image
                    processed_image = preprocess_image(filepath)
                    
                    if processed_image is None:
                        results.append({
                            'filename': file.filename,
                            'error': 'Failed to process image'
                        })
                        continue
                    
                    # Make prediction
                    prediction = model.predict(processed_image)
                    threshold = 0.5  # Default threshold
                    
                    # Handle 2-class output: [probability_normal, probability_tuberculosis]
                    if len(prediction[0]) == 2:  # Softmax output with 2 classes
                        prob_normal = float(prediction[0][0])
                        prob_tuberculosis = float(prediction[0][1])
                        predicted_class = "Tuberculosis" if prob_tuberculosis > prob_normal else "Normal"
                        confidence = max(prob_normal, prob_tuberculosis)
                        probability = prob_tuberculosis  # Use tuberculosis probability for consistency
                    else:  # Single output (sigmoid)
                        probability = float(prediction[0][0])
                        predicted_class = "Tuberculosis" if probability >= threshold else "Normal"
                        confidence = probability if predicted_class == "Tuberculosis" else 1 - probability
                    
                    result = {
                        'filename': original_filename,
                        'saved_filename': filename,
                        'predicted_class': predicted_class,
                        'probability': probability,
                        'confidence': confidence,
                        'threshold': threshold,
                        'timestamp': timestamp,
                        'image_url': f"/uploads/{filename}",
                        'recommendation': get_recommendation(predicted_class, confidence)
                    }
                    
                    results.append(result)
                
                except Exception as e:
                    results.append({
                        'filename': file.filename,
                        'error': str(e)
                    })
        
        # Save batch results
        batch_result_file = os.path.join(app.config['RESULTS_FOLDER'], f"{timestamp}_batch_results.json")
        with open(batch_result_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        return jsonify({
            'results': results,
            'total_files': len(files),
            'successful_predictions': len([r for r in results if 'error' not in r]),
            'batch_id': timestamp
        })
    
    except Exception as e:
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500

@app.route('/results')
def results():
    """Results page"""
    return render_template('results.html')

@app.route('/api/results')
def get_results():
    """API endpoint to get all results"""
    try:
        def collect_results():
            items = []
            for json_name in os.listdir(app.config['RESULTS_FOLDER']):
                if not json_name.endswith('.json'):
                    continue
                json_path = os.path.join(app.config['RESULTS_FOLDER'], json_name)
                try:
                    with open(json_path, 'r') as f:
                        content = json.load(f)
                    # Batch results file
                    if isinstance(content, dict) and 'results' in content:
                        batch_id = content.get('batch_id')
                        for r in content.get('results', []):
                            item = dict(r)
                            item['result_file'] = json_name
                            # Ensure timestamp
                            if 'timestamp' not in item and batch_id:
                                item['timestamp'] = batch_id
                            # Ensure image_url
                            saved_fn = item.get('saved_filename') or item.get('filename')
                            if saved_fn and 'image_url' not in item:
                                item['image_url'] = f"/uploads/{saved_fn}"
                            items.append(item)
                    else:
                        # Single result file
                        item = dict(content)
                        item['result_file'] = json_name
                        saved_fn = item.get('filename')
                        if saved_fn and 'image_url' not in item:
                            item['image_url'] = f"/uploads/{saved_fn}"
                        items.append(item)
                except Exception as e:
                    print(f"Error reading result file {json_name}: {e}")
                    continue
            # Sort by timestamp (newest first)
            try:
                items.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
            except Exception:
                pass
            return items

        items = collect_results()
        return jsonify(items)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/api/model_info')
def model_info():
    """API endpoint to get model information"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get model summary
        model_summary = []
        model.summary(print_fn=lambda x: model_summary.append(x))
        
        info = {
            'model_name': 'TB Detection CNN',
            'input_shape': model.input_shape,
            'output_shape': model.output_shape,
            'total_params': model.count_params(),
            'trainable_params': sum([tf.keras.utils.count_params(w) for w in model.trainable_weights]),
            'non_trainable_params': sum([tf.keras.utils.count_params(w) for w in model.non_trainable_weights]),
            'model_summary': model_summary
        }
        
        return jsonify(info)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

# Template routes
@app.route('/templates/<path:filename>')
def templates(filename):
    return send_from_directory('templates', filename)

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# Serve uploaded images
@app.route('/uploads/<path:filename>')
def uploaded_files(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error_code=404, error_message="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error_code=500, error_message="Internal server error"), 500

if __name__ == '__main__':
    # Load model before starting the app
    print("Loading TB Detection Model...")
    model_loaded = load_model()
    
    if model_loaded:
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check model files.")