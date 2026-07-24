
import os
import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify, render_template, url_for
from PIL import Image
from scipy.ndimage import binary_fill_holes
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

app = Flask(__name__)

# Muat model ONNX
MODEL_PATH = "klasifikasi_lele.onnx"
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

# def preprocess_image(image_file):
#     # 1. Baca gambar dan jadikan Grayscale ('L')
#     img = Image.open(image_file).convert('L')
    
#     # 2. Resize ke 100x100
#     img = img.resize((100, 100))
    
#     # 3. Ubah ke array numpy (TIDAK dibagi 255.0)
#     img_array = np.array(img).astype(np.float32)
    
#     # 4. Tambahkan dimensi untuk [Batch, Channel, Height, Width]
#     img_array = np.expand_dims(img_array, axis=0) # Tambah channel
#     img_array = np.expand_dims(img_array, axis=0) # Tambah batch
    
#     return img_array

def preprocess_image(image_file):
  # --- 1, 2, & 3. Baca gambar dan konversi ke Grayscale ('L') ---
  # PIL otomatis menangani gambar RGB maupun Grayscale
  img_pil = Image.open(image_file).convert("L")
  I_gray = np.array(img_pil)

  # --- 4. Buat Masking (Otsu Threshold & Morfologi) ---
  # Setara: BW = imbinarize(I_gray)
  thresh_val = threshold_otsu(I_gray)
  BW = I_gray > thresh_val

  # Setara: BW = imfill(BW, 'holes') (Isi lubang di area ikan)
  BW = binary_fill_holes(BW)

  # Setara: BW = bwareaopen(BW, 50) (Buang noise < 50 piksel)
  BW = remove_small_objects(BW, min_size=50)

  # --- 5. Terapkan Masking ke Gambar ---
  # Setara: I_gray(~BW) = 0 (Piksel background jadi hitam)
  I_gray_masked = I_gray.copy()
  I_gray_masked[~BW] = 0

  # --- 6. Resize ke dimensi input layer CNN (100x100) ---
  # Setara: Iout = imresize(I_gray, [100 100])
  img_resized = Image.fromarray(I_gray_masked).resize(
      (100, 100), Image.Resampling.BILINEAR
  )

  # --- 7. Ubah ke array numpy (TIDAK dibagi 255.0) & Siapkan format CNN ---
  img_array = np.array(img_resized).astype(np.float32)

  # Tambah dimensi untuk format PyTorch [Batch, Channel, Height, Width]
  img_array = np.expand_dims(img_array, axis=0)  # Tambah Channel -> (1, 100, 100)
  img_array = np.expand_dims(
      img_array, axis=0
  )  # Tambah Batch -> (1, 1, 100, 100)

  return img_array

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Menyesuaikan dengan tag 'name="gambar"' di form HTML 
    if 'gambar' not in request.files: 
        return "Silakan pilih gambar terlebih dahulu"
    
    file = request.files['gambar']
    try:
        # Simpan gambar ke folder static agar bisa dirender dan ditampilkan di index.html
        filepath = os.path.join('static', file.filename)
        file.save(filepath)
        
        # Proses deteksi menggunakan model ONNX
        input_data = preprocess_image(filepath)
        result = session.run(None, {input_name: input_data})
        
        probabilities = result[0][0]
        predicted_class = int(np.argmax(probabilities))
        
        # Array klasifikasi dikembalikan untuk 2 kelas
        nama_kelas = ["Ikan Lele Sehat", "Ikan Lele Tidak Sehat"] 
        hasil_nama = nama_kelas[predicted_class]
        confidence = float(probabilities[predicted_class])
        
        # Arahkan ke halaman hasil (index.html) dan bawa data hasil prediksi
        return render_template('index.html', 
                               gambar_path=url_for('static', filename=file.filename), 
                               kelas=hasil_nama, 
                               akurasi=round(confidence * 100, 2))
        
    except Exception as e:
        return f"Gagal memproses gambar: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)