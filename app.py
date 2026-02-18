from flask import Flask, render_template, request, jsonify, send_from_directory
import os, uuid, base64, requests, io
from PIL import Image, ImageFilter, ImageEnhance
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def enhance_with_huggingface(image_bytes):
    """Use Hugging Face free inference API for super resolution"""
    # Try Real-ESRGAN via HuggingFace inference API (free tier)
    API_URL = "https://api-inference.huggingface.co/models/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr"
    
    headers = {}  # No API key needed for free tier (rate limited)
    
    try:
        response = requests.post(
            API_URL,
            headers=headers,
            data=image_bytes,
            timeout=60
        )
        if response.status_code == 200 and 'image' in response.headers.get('content-type', ''):
            return response.content, "huggingface"
        elif response.status_code == 503:
            # Model loading, return None to fallback
            return None, "loading"
        else:
            return None, f"error_{response.status_code}"
    except Exception as e:
        return None, f"exception_{str(e)}"

def enhance_locally(img, scale=2, enhancement_level="medium"):
    """High-quality local enhancement as fallback"""
    w, h = img.size

    # Convert to RGB if needed
    if img.mode in ('RGBA', 'LA', 'P'):
        background = Image.new('RGB', img.size, (255, 255, 255))
        if img.mode == 'P':
            img = img.convert('RGBA')
        if img.mode in ('RGBA', 'LA'):
            background.paste(img, mask=img.split()[-1])
            img = background
        else:
            img = img.convert('RGB')
    elif img.mode != 'RGB':
        img = img.convert('RGB')

    # Step 1: Upscale using LANCZOS
    new_w, new_h = w * scale, h * scale
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # Step 2: Apply enhancement based on level
    if enhancement_level == "light":
        img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=80, threshold=2))
        img = ImageEnhance.Sharpness(img).enhance(1.2)
        img = ImageEnhance.Contrast(img).enhance(1.05)
        img = ImageEnhance.Color(img).enhance(1.05)
    elif enhancement_level == "medium":
        img = img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=2))
        img = ImageEnhance.Sharpness(img).enhance(1.5)
        img = ImageEnhance.Contrast(img).enhance(1.1)
        img = ImageEnhance.Color(img).enhance(1.1)
        img = ImageEnhance.Brightness(img).enhance(1.02)
    elif enhancement_level == "strong":
        img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=1))
        img = ImageEnhance.Sharpness(img).enhance(2.0)
        img = ImageEnhance.Contrast(img).enhance(1.2)
        img = ImageEnhance.Color(img).enhance(1.15)
        img = ImageEnhance.Brightness(img).enhance(1.03)
        # Second pass sharpening
        img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=80, threshold=3))

    return img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/enhance', methods=['POST'])
def enhance():
    if 'image' not in request.files:
        return jsonify({'error': 'Nenhuma imagem enviada'}), 400

    file = request.files['image']
    if not file or not allowed_file(file.filename):
        return jsonify({'error': 'Tipo de arquivo não suportado'}), 400

    scale = int(request.form.get('scale', 2))
    enhancement = request.form.get('enhancement', 'medium')
    use_ai = request.form.get('use_ai', 'true') == 'true'

    # Read image
    image_bytes = file.read()
    img = Image.open(io.BytesIO(image_bytes))
    original_size = img.size

    uid = str(uuid.uuid4())[:8]
    orig_filename = f"{uid}_original.jpg"
    result_filename = f"{uid}_enhanced.jpg"
    orig_path = os.path.join(app.config['UPLOAD_FOLDER'], orig_filename)
    result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)

    # Save original (convert to RGB for JPEG)
    orig_save = img.copy()
    if orig_save.mode in ('RGBA', 'P', 'LA'):
        orig_save = orig_save.convert('RGB')
    orig_save.save(orig_path, 'JPEG', quality=90)

    method_used = "local"

    if use_ai:
        # Try HuggingFace API
        # Resize to max 512px for faster API response
        api_img = img.copy()
        if max(api_img.size) > 512:
            ratio = 512 / max(api_img.size)
            api_img = api_img.resize((int(api_img.width * ratio), int(api_img.height * ratio)), Image.LANCZOS)
        
        # Convert to JPEG bytes for API
        buf = io.BytesIO()
        if api_img.mode in ('RGBA', 'P', 'LA'):
            api_img = api_img.convert('RGB')
        api_img.save(buf, format='JPEG', quality=90)
        api_bytes = buf.getvalue()

        result_bytes, status = enhance_with_huggingface(api_bytes)

        if result_bytes:
            result_img = Image.open(io.BytesIO(result_bytes))
            # Apply additional local enhancements on top
            if enhancement != "none":
                result_img = ImageEnhance.Sharpness(result_img).enhance(1.2)
                result_img = ImageEnhance.Color(result_img).enhance(1.05)
            result_img.save(result_path, 'JPEG', quality=95)
            method_used = "ai_superresolution"
        else:
            # Fallback to local
            result_img = enhance_locally(img, scale, enhancement)
            result_img.save(result_path, 'JPEG', quality=95)
            method_used = f"local_fallback ({status})"
    else:
        result_img = enhance_locally(img, scale, enhancement)
        result_img.save(result_path, 'JPEG', quality=95)

    enhanced_size = result_img.size

    return jsonify({
        'original_url': f'/static/uploads/{orig_filename}',
        'enhanced_url': f'/static/results/{result_filename}',
        'original_size': f'{original_size[0]}x{original_size[1]}',
        'enhanced_size': f'{enhanced_size[0]}x{enhanced_size[1]}',
        'method': method_used,
        'download_name': result_filename
    })

@app.route('/download/<filename>')
def download(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename, as_attachment=True)

if __name__ == '__main__':
    os.makedirs('static/uploads', exist_ok=True)
    os.makedirs('static/results', exist_ok=True)
    app.run(debug=True, port=5000)
