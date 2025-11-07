import os
import numpy as np
import faiss
import cv2
from tqdm import tqdm
import time
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from rembg import remove
from PIL import Image
import io
import warnings
warnings.filterwarnings('ignore')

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

# ✅ Enhanced background removal with better object detection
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
        print(f"⚠️ Background removal failed for image: {e}")
        # Fallback: load original image
        img = image.load_img(input_image_path, target_size=output_size)
        return image.img_to_array(img)

# ✅ Process and save dataset
def process_and_save_dataset(input_path, output_path):
    """Process all dataset images with background removal"""
    if os.path.exists(output_path):
        print(f"✅ Processed dataset already exists at: {output_path}")
        response = input("Do you want to reprocess? (yes/no): ").lower()
        if response != 'yes':
            return output_path

    print("🔄 Processing dataset images: Removing backgrounds...")
    os.makedirs(output_path, exist_ok=True)

    processed_count = 0
    image_paths = []

    # Collect all images
    all_images = []
    for root, _, files in os.walk(input_path):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_images.append((root, f))
    
    print(f"📸 Found {len(all_images)} images to process")

    # Process with progress bar
    for root, f in tqdm(all_images, desc="Processing images"):
        input_image_path = os.path.join(root, f)

        # Create output directory structure
        relative_path = os.path.relpath(root, input_path)
        output_dir = os.path.join(output_path, relative_path)
        os.makedirs(output_dir, exist_ok=True)

        try:
            # Remove background and save
            processed_img = remove_background_and_place_on_white(input_image_path)

            output_image_path = os.path.join(output_dir, f)
            processed_img_pil = Image.fromarray(processed_img.astype('uint8'))
            processed_img_pil.save(output_image_path, 'JPEG', quality=95)
            image_paths.append(output_image_path)
            processed_count += 1

        except Exception as e:
            print(f"\n⚠️ Failed to process {f}: {e}")
            # Copy original as fallback
            import shutil
            output_image_path = os.path.join(output_dir, f)
            try:
                shutil.copy2(input_image_path, output_image_path)
                image_paths.append(output_image_path)
                processed_count += 1
            except:
                pass

    print(f"\n✅ Processed {processed_count} images. Saved to: {output_path}")
    return output_path

# ✅ Enhanced embedding generation
def generate_robust_embedding(img_array, model):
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

# ✅ MAIN TRAINING CODE
def main():
    print("\n" + "="*60)
    print("🚀 JEWELRY AI SEARCH - TRAINING PHASE")
    print("="*60)
    print("\nThis script will:")
    print("1. Process all jewelry images (remove backgrounds)")
    print("2. Extract deep learning features")
    print("3. Build FAISS search index")
    print("4. Save artifacts for Flask application")
    print("\n" + "="*60 + "\n")

    # Configuration
    dataset_path = input("Enter your dataset path (e.g., /content/jewe): ").strip()
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path not found: {dataset_path}")
        return
    
    processed_dataset_path = "Processed_Jewellery_Data"
    
    # Step 1: Load Model
    print("\n📦 STEP 1: Loading Enhanced Model")
    print("-" * 60)
    model = create_enhanced_model()
    print("✅ Model loaded successfully!\n")

    # Step 2: Process dataset
    print("📦 STEP 2: Processing Dataset Images")
    print("-" * 60)
    processed_dataset_path = process_and_save_dataset(dataset_path, processed_dataset_path)
    print()

    # Step 3: Collect all processed image paths
    print("📦 STEP 3: Collecting Processed Images")
    print("-" * 60)
    image_paths = []
    for root, _, files in os.walk(processed_dataset_path):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(root, f))
    print(f"✅ Found {len(image_paths)} processed images\n")

    if len(image_paths) == 0:
        print("❌ No images found in processed dataset!")
        return

    # Step 4: Generate embeddings
    print("📦 STEP 4: Generating Embeddings")
    print("-" * 60)
    embeddings = []
    processed_image_paths = []
    start_time = time.time()

    # Process images individually for robust embeddings
    with tqdm(total=len(image_paths), desc="Extracting features") as pbar:
        for img_path in image_paths:
            try:
                img = image.load_img(img_path, target_size=(224, 224))
                img_array = image.img_to_array(img)

                # Generate robust embedding
                robust_embedding = generate_robust_embedding(img_array, model)

                embeddings.append(robust_embedding)
                processed_image_paths.append(img_path)

            except Exception as e:
                print(f"\n⚠️ Failed to process {os.path.basename(img_path)}: {e}")

            pbar.update(1)

    if not embeddings:
        print("\n❌ No embeddings generated. Exiting.")
        return

    embeddings = np.array(embeddings)
    image_paths = np.array(processed_image_paths)
    
    elapsed_time = time.time() - start_time
    print(f"\n✅ Generated {len(embeddings)} embeddings")
    print(f"📊 Embedding shape: {embeddings.shape}")
    print(f"⏱️ Time taken: {elapsed_time:.2f} seconds")
    print(f"⚡ Average time per image: {elapsed_time/len(embeddings):.3f} seconds\n")

    # Step 5: Build FAISS index
    print("📦 STEP 5: Building FAISS Search Index")
    print("-" * 60)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype('float32'))
    print(f"✅ FAISS index built with dimension {dimension}\n")

    # Step 6: Save everything
    print("📦 STEP 6: Saving Trained Model Artifacts")
    print("-" * 60)
    
    np.save("enhanced_embeddings.npy", embeddings)
    print("✅ Saved: enhanced_embeddings.npy")
    
    np.save("enhanced_image_paths.npy", image_paths)
    print("✅ Saved: enhanced_image_paths.npy")
    
    faiss.write_index(index, "faiss_index.bin")
    print("✅ Saved: faiss_index.bin")

    # Save model info
    model_info = {
        'input_shape': (224, 224, 3),
        'embedding_dim': dimension,
        'dataset_size': len(image_paths),
        'creation_time': time.time(),
        'model_type': 'EfficientNetB0-MultiLayer'
    }
    np.save("model_info.npy", model_info)
    print("✅ Saved: model_info.npy")

    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\n📊 Summary:")
    print(f"   ✅ Total images processed: {len(image_paths)}")
    print(f"   ✅ Embedding dimension: {dimension}")
    print(f"   ✅ Total training time: {elapsed_time:.2f} seconds")
    print("\n📁 Generated files (ready for Flask app):")
    print("   - enhanced_embeddings.npy")
    print("   - enhanced_image_paths.npy")
    print("   - faiss_index.bin")
    print("   - model_info.npy")
    print("\n🚀 Next step: Run your Flask application (app.py)")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()