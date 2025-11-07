import os
import numpy as np
import faiss
import cv2
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from rembg import remove
from PIL import Image
import io
import time
from pathlib import Path
import shutil

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'static/results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_RESULTS = 10

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables for model and index
model = None
index = None
embeddings = None
image_paths = None

# ✅ Enhanced feature extraction with multiple layers
def create_enhanced_model():
    """Create enhanced model with multiple feature layers"""
    print("🔄 Creating enhanced multi-layer model...")
    base_model = EfficientNetB0(weights='imagenet', include_top=False, pooling=None)

    # Extract features from multiple layers
    layer_names = ['block6a_expand_activation', 'block7a_expand_activation', 'top_activation']
    layer_outputs = [base_model.get_layer(name).output for name in layer_names]

    # Global average pooling for each layer
    pooled_outputs = []
    for output in layer_outputs:
        pooled = tf.keras.layers.GlobalAveragePooling2D()(output)
        pooled_outputs.append(pooled)

    # Concatenate all features
    concatenated = tf.keras.layers.Concatenate()(pooled_outputs)

    # Final normalization
    normalized = tf.keras.layers.Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(concatenated)

    enhanced_model = Model(inputs=base_model.input, outputs=normalized)
    print("✅ Enhanced model created successfully!")
    return enhanced_model

# ✅ Enhanced background removal
def remove_background_and_place_on_white(input_image_path, output_size=(224, 224)):
    """Enhanced background removal with better object positioning"""
    try:
        # Read the input image
        with open(input_image_path, 'rb') as f:
            input_image = f.read()

        # Remove background
        output_image = remove(input_image)

        # Convert to PIL Image
        img_pil = Image.open(io.BytesIO(output_image))

        # Convert to RGB if necessary
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')

        # Detect object bounds for better positioning
        img_array = np.array(img_pil)
        if img_array.shape[-1] == 4:  # RGBA
            alpha_channel = img_array[:, :, 3]
            non_empty_pixels = np.where(alpha_channel > 0)
        else:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            non_empty_pixels = np.where(gray > 10)

        if len(non_empty_pixels[0]) > 0 and len(non_empty_pixels[1]) > 0:
            min_y, max_y = np.min(non_empty_pixels[0]), np.max(non_empty_pixels[0])
            min_x, max_x = np.min(non_empty_pixels[1]), np.max(non_empty_pixels[1])

            # Crop to object bounds
            object_crop = img_array[min_y:max_y, min_x:max_x]
            img_pil = Image.fromarray(object_crop)

        # Create white background
        white_bg = Image.new('RGB', output_size, (255, 255, 255))

        # Resize image while maintaining aspect ratio with padding
        img_pil.thumbnail((output_size[0] - 20, output_size[1] - 20), Image.Resampling.LANCZOS)

        # Calculate position to center the image
        x = (output_size[0] - img_pil.size[0]) // 2
        y = (output_size[1] - img_pil.size[1]) // 2

        # Paste the image on white background
        if hasattr(img_pil, 'mode') and img_pil.mode == 'RGBA':
            white_bg.paste(img_pil, (x, y), img_pil.split()[-1])
        else:
            white_bg.paste(img_pil, (x, y))

        # Convert to numpy array
        result_array = np.array(white_bg)
        return result_array

    except Exception as e:
        print(f"⚠️ Background removal failed, using original: {e}")
        # Fallback: load original image
        img = image.load_img(input_image_path, target_size=output_size)
        return image.img_to_array(img)

# ✅ Generate robust embedding
def generate_robust_embedding(img_array):
    """Generate robust embedding using multiple transformations"""
    embeddings = []

    # Original image
    original_embedding = model.predict(np.expand_dims(img_array, axis=0), verbose=0)
    embeddings.append(original_embedding[0])

    try:
        # Mild transformations for robustness
        transformations = [img_array]

        # Small rotations
        for angle in [-3, 3]:
            M = cv2.getRotationMatrix2D((112, 112), angle, 1.0)
            rotated = cv2.warpAffine(img_array, M, (224, 224))
            transformations.append(rotated)

        # Process each transformation
        for transformed_img in transformations:
            if len(transformed_img.shape) == 3:
                transformed_input = preprocess_input(np.expand_dims(transformed_img, axis=0).astype('float32'))
                embedding = model.predict(transformed_input, verbose=0)[0]
                embeddings.append(embedding)

    except Exception as e:
        print(f"⚠️ Robust embedding generation failed: {e}")

    # Average all embeddings
    avg_embedding = np.mean(embeddings, axis=0)
    return avg_embedding / np.linalg.norm(avg_embedding)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def initialize_model():
    """Load model and pre-trained artifacts"""
    global model, index, embeddings, image_paths
    
    print("🚀 Initializing enhanced model system...")
    
    # Create enhanced model
    model = create_enhanced_model()
    
    # Try loading pre-trained artifacts
    if os.path.exists("enhanced_embeddings.npy") and os.path.exists("enhanced_image_paths.npy") and os.path.exists("faiss_index.bin"):
        print("📂 Loading pre-trained artifacts...")
        try:
            embeddings = np.load("enhanced_embeddings.npy")
            image_paths = np.load("enhanced_image_paths.npy", allow_pickle=True)
            index = faiss.read_index("faiss_index.bin")
            print(f"✅ Loaded {len(image_paths)} pre-trained embeddings")
            return
        except Exception as e:
            print(f"⚠️ Error loading artifacts: {e}")
    
    print("❌ Pre-trained artifacts not found!")
    print("⚠️ Please run the training script first to generate:")
    print("   - enhanced_embeddings.npy")
    print("   - enhanced_image_paths.npy")
    print("   - faiss_index.bin")
    print("\n💡 The Flask app will start, but searches will fail until training is complete.")

def search_similar(image_path, k=10):
    """Search for similar images using enhanced model"""
    if model is None or index is None:
        return [], []
    
    try:
        start_time = time.time()
        
        # Process query image with background removal
        print("🔄 Processing query image...")
        processed_img = remove_background_and_place_on_white(image_path)
        img_array = processed_img.astype('float32')
        
        # Generate robust embedding
        print("🔍 Generating query embedding...")
        query_embedding = generate_robust_embedding(img_array)
        query_embedding = query_embedding.astype('float32').reshape(1, -1)
        
        # Search in FAISS index
        print("🔎 Searching in database...")
        distances, indices = index.search(query_embedding, k)
        
        # Get results
        similar_paths = [image_paths[i] for i in indices[0]]
        scores = distances[0].tolist()
        
        search_time = time.time() - start_time
        print(f"✅ Search completed in {search_time:.2f}s")
        
        return similar_paths, scores
        
    except Exception as e:
        print(f"❌ Error in search: {e}")
        return [], []

def copy_results_to_static(results, query_filename):
    """Copy result images to static folder for web display"""
    result_urls = []
    
    # Copy query image (processed version with white background)
    query_dest = os.path.join(RESULTS_FOLDER, f"query_{query_filename}")
    if os.path.exists(os.path.join(UPLOAD_FOLDER, query_filename)):
        # Process query image and save
        processed_img = remove_background_and_place_on_white(
            os.path.join(UPLOAD_FOLDER, query_filename)
        )
        processed_pil = Image.fromarray(processed_img.astype('uint8'))
        processed_pil.save(query_dest, 'JPEG', quality=95)
    
    # Copy result images
    for idx, img_path in enumerate(results):
        if os.path.exists(img_path):
            ext = os.path.splitext(img_path)[1]
            result_filename = f"result_{idx}_{int(time.time())}{ext}"
            result_dest = os.path.join(RESULTS_FOLDER, result_filename)
            shutil.copy(img_path, result_dest)
            result_urls.append(f"/static/results/{result_filename}")
    
    return f"/static/results/query_{query_filename}", result_urls

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload JPG, JPEG, or PNG'}), 400
    
    if model is None or index is None:
        return jsonify({'error': 'Model not initialized. Please run training script first.'}), 500
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        print(f"\n{'='*60}")
        print(f"🔍 Processing new search request")
        print(f"📁 File: {unique_filename}")
        
        # Search for similar images
        start_time = time.time()
        results, scores = search_similar(filepath, k=MAX_RESULTS)
        search_time = time.time() - start_time
        
        if not results:
            return jsonify({'error': 'No similar images found. This could mean the database is empty or the image is too different from the dataset.'}), 404
        
        # Copy images to static folder
        query_url, result_urls = copy_results_to_static(results, unique_filename)
        
        # Prepare response
        response_data = {
            'query_image': query_url,
            'search_time': round(search_time, 2),
            'results': [
                {
                    'image_url': url,
                    'similarity': round(float(score * 100), 1),
                    'score': round(float(score), 3)
                }
                for url, score in zip(result_urls, scores)
            ]
        }
        
        print(f"✅ Found {len(results)} matches")
        print(f"⏱️ Total time: {search_time:.2f}s")
        print(f"{'='*60}\n")
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"❌ Error processing request: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health')
def health():
    status = {
        'status': 'healthy' if model is not None else 'degraded',
        'model_loaded': model is not None,
        'index_loaded': index is not None,
        'dataset_size': len(image_paths) if image_paths is not None else 0
    }
    return jsonify(status)

if __name__ == '__main__':
    print("="*60)
    print("🚀 Starting Enhanced Jewelry AI Search Application")
    print("="*60)
    print("\n📋 System Features:")
    print("   ✅ Multi-layer EfficientNet feature extraction")
    print("   ✅ Automatic background removal")
    print("   ✅ Robust embedding generation")
    print("   ✅ FAISS similarity search")
    print("   ✅ White background preprocessing")
    print("\n")
    
    initialize_model()
    
    print("\n" + "="*60)
    if model is not None and index is not None:
        print("✅ Server ready! Access at http://localhost:5000")
        print(f"📊 Loaded dataset: {len(image_paths)} images")
    else:
        print("⚠️  Server starting in LIMITED mode")
        print("    Run training script first to enable full functionality")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)