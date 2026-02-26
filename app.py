from flask import Flask, render_template, request, jsonify, send_from_directory
import os, uuid, requests, io, tempfile, subprocess, shutil
import shlex
from PIL import Image, ImageFilter, ImageEnhance, ImageOps

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
TOOLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")


def resolve_executable(env_name, bundled_name):
    env_path = os.getenv(env_name)
    if env_path and os.path.exists(env_path):
        return env_path

    bundled_path = os.path.join(TOOLS_DIR, bundled_name)
    if os.path.exists(bundled_path):
        return bundled_path

    return shutil.which(bundled_name)


def ensure_rgb(img):
    if img.mode in ('RGBA', 'LA', 'P'):
        background = Image.new('RGB', img.size, (255, 255, 255))
        if img.mode == 'P':
            img = img.convert('RGBA')
        if img.mode in ('RGBA', 'LA'):
            background.paste(img, mask=img.split()[-1])
            return background
        return img.convert('RGB')
    if img.mode != 'RGB':
        return img.convert('RGB')
    return img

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
    """Advanced local enhancement pipeline for sharper and cleaner upscaling."""
    w, h = img.size

    # Convert to RGB if needed
    img = ensure_rgb(img)

    # Step 1: Progressive upscale is more stable than a single aggressive jump.
    target_w, target_h = w * scale, h * scale
    current_w, current_h = w, h
    while current_w < target_w or current_h < target_h:
        next_w = min(target_w, int(current_w * 1.6))
        next_h = min(target_h, int(current_h * 1.6))
        img = img.resize((next_w, next_h), Image.LANCZOS)
        current_w, current_h = img.size

    # Step 2: Tuned presets for denoise + local contrast + luminance-focused sharpen.
    presets = {
        "light": {
            "denoise": False,
            "autocontrast_cutoff": 1,
            "radius": 1.1,
            "percent": 95,
            "threshold": 2,
            "contrast": 1.05,
            "color": 1.05,
            "brightness": 1.01,
            "micro_pass": False,
        },
        "medium": {
            "denoise": True,
            "autocontrast_cutoff": 2,
            "radius": 1.6,
            "percent": 145,
            "threshold": 2,
            "contrast": 1.11,
            "color": 1.10,
            "brightness": 1.02,
            "micro_pass": True,
        },
        "strong": {
            "denoise": True,
            "autocontrast_cutoff": 3,
            "radius": 2.0,
            "percent": 200,
            "threshold": 1,
            "contrast": 1.18,
            "color": 1.13,
            "brightness": 1.03,
            "micro_pass": True,
        },
    }
    cfg = presets.get(enhancement_level, presets["medium"])

    y, cb, cr = img.convert("YCbCr").split()

    if cfg["denoise"]:
        # Median denoise helps reduce JPEG grain before sharpening.
        y = y.filter(ImageFilter.MedianFilter(size=3))

    y = ImageOps.autocontrast(y, cutoff=cfg["autocontrast_cutoff"])
    y = y.filter(
        ImageFilter.UnsharpMask(
            radius=cfg["radius"],
            percent=cfg["percent"],
            threshold=cfg["threshold"]
        )
    )

    if cfg["micro_pass"]:
        y = y.filter(ImageFilter.UnsharpMask(radius=0.7, percent=65, threshold=3))

    img = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(cfg["contrast"])
    img = ImageEnhance.Color(img).enhance(cfg["color"])
    img = ImageEnhance.Brightness(img).enhance(cfg["brightness"])

    return img


def run_realesrgan(input_path, output_path, scale=4):
    exe = resolve_executable("REALESRGAN_EXE", "realesrgan-ncnn-vulkan.exe")
    if not exe:
        return None, "missing_realesrgan"

    model = os.getenv("REALESRGAN_MODEL", "realesrgan-x4plus")
    cmd = [
        exe,
        "-i", input_path,
        "-o", output_path,
        "-s", str(scale),
        "-n", model,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            return None, f"realesrgan_error_{proc.returncode}"
        if not os.path.exists(output_path):
            return None, "realesrgan_no_output"
        return output_path, "ok"
    except Exception as exc:
        return None, f"realesrgan_exception_{exc}"


def run_from_template(env_name, input_path, output_path, timeout=600):
    template = os.getenv(env_name, "").strip()
    if not template:
        return None, f"missing_{env_name.lower()}"

    try:
        cmd = shlex.split(template.format(input=input_path, output=output_path), posix=False)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            return None, f"{env_name.lower()}_error_{proc.returncode}"
        if not os.path.exists(output_path):
            return None, f"{env_name.lower()}_no_output"
        return output_path, "ok"
    except Exception as exc:
        return None, f"{env_name.lower()}_exception_{exc}"


def run_restormer(input_path, output_path):
    custom_out, custom_status = run_from_template("RESTORMER_CMD", input_path, output_path, timeout=900)
    if custom_out:
        return custom_out, "ok"
    if not custom_status.startswith("missing_restormer_cmd"):
        return None, custom_status

    exe = resolve_executable("RESTORMER_EXE", "restormer-ncnn-vulkan.exe")
    if not exe:
        return None, "missing_restormer"

    cmd = [exe, "-i", input_path, "-o", output_path]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            return None, f"restormer_error_{proc.returncode}"
        if not os.path.exists(output_path):
            return None, "restormer_no_output"
        return output_path, "ok"
    except Exception as exc:
        return None, f"restormer_exception_{exc}"


def run_codeformer(input_path, output_path):
    custom_out, custom_status = run_from_template("CODEFORMER_CMD", input_path, output_path, timeout=600)
    if custom_out:
        return custom_out, "ok"
    if not custom_status.startswith("missing_codeformer_cmd"):
        return None, custom_status

    exe = resolve_executable("CODEFORMER_EXE", "codeformer-ncnn-vulkan.exe")
    if not exe:
        return None, "missing_codeformer"

    cmd = [exe, "-i", input_path, "-o", output_path, "-s", "1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            return None, f"codeformer_error_{proc.returncode}"
        if not os.path.exists(output_path):
            return None, "codeformer_no_output"
        return output_path, "ok"
    except Exception as exc:
        return None, f"codeformer_exception_{exc}"


def run_gfpgan(input_path, output_path, scale=2):
    exe = resolve_executable("GFPGAN_EXE", "gfpgan-ncnn-vulkan.exe")
    if not exe:
        return None, "missing_gfpgan"

    cmd = [
        exe,
        "-i", input_path,
        "-o", output_path,
        "-s", str(scale),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            return None, f"gfpgan_error_{proc.returncode}"
        if not os.path.exists(output_path):
            return None, "gfpgan_no_output"
        return output_path, "ok"
    except Exception as exc:
        return None, f"gfpgan_exception_{exc}"


def enhance_with_local_ai_tools(img, scale=2, enhancement_level="medium"):
    """Try local deblur + upscaling + face restore and refine output."""
    img = ensure_rgb(img)
    with tempfile.TemporaryDirectory() as td:
        input_path = os.path.join(td, "input.png")
        deblur_path = os.path.join(td, "deblur.png")
        sr_path = os.path.join(td, "sr.png")
        codeformer_path = os.path.join(td, "codeformer.png")
        gfpgan_path = os.path.join(td, "gfpgan.png")
        img.save(input_path, "PNG")

        pre_sr_path = input_path
        deblur_file, deblur_status = run_restormer(input_path, deblur_path)
        if deblur_file:
            pre_sr_path = deblur_file
            deblur_method = "restormer"
        else:
            deblur_method = f"no_deblur ({deblur_status})"

        sr_file, sr_status = run_realesrgan(pre_sr_path, sr_path, scale=scale)
        if not sr_file:
            return None, f"{deblur_method} | {sr_status}"

        # Optional face restoration step: CodeFormer first, then GFPGAN fallback.
        final_path = sr_file
        codeformer_file, codeformer_status = run_codeformer(sr_file, codeformer_path)
        if codeformer_file:
            final_path = codeformer_file
            face_method = "codeformer"
        else:
            gfpgan_file, gfpgan_status = run_gfpgan(sr_file, gfpgan_path, scale=1)
            if gfpgan_file:
                final_path = gfpgan_file
                face_method = "gfpgan"
            else:
                face_method = f"none ({codeformer_status} | {gfpgan_status})"

        result_img = Image.open(final_path).copy()
        result_img = enhance_locally(result_img, scale=1, enhancement_level=enhancement_level)
        method = f"local_ai ({deblur_method} -> realesrgan -> {face_method})"
        return result_img, method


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
        # Priority: local AI tools (Real-ESRGAN/GFPGAN) -> Hugging Face -> local fallback.
        result_img, local_ai_status = enhance_with_local_ai_tools(
            img, scale=scale, enhancement_level=enhancement
        )

        if result_img:
            result_img.save(result_path, 'JPEG', quality=95)
            method_used = local_ai_status
        else:
            # Try HuggingFace API
            api_img = img.copy()
            max_api_input = 1024
            if max(api_img.size) > max_api_input:
                ratio = max_api_input / max(api_img.size)
                api_img = api_img.resize((int(api_img.width * ratio), int(api_img.height * ratio)), Image.LANCZOS)

            # Convert to JPEG bytes for API
            buf = io.BytesIO()
            api_img = ensure_rgb(api_img)
            api_img.save(buf, format='JPEG', quality=90)
            api_bytes = buf.getvalue()

            result_bytes, hf_status = enhance_with_huggingface(api_bytes)

            if result_bytes:
                result_img = Image.open(io.BytesIO(result_bytes))
                target_size = (original_size[0] * scale, original_size[1] * scale)
                if result_img.size != target_size:
                    result_img = result_img.resize(target_size, Image.LANCZOS)

                # Refine AI output with the same tuned local pipeline.
                result_img = enhance_locally(result_img, scale=1, enhancement_level=enhancement)
                result_img.save(result_path, 'JPEG', quality=95)
                method_used = f"hf_swin2sr ({local_ai_status})"
            else:
                # Fallback to local
                result_img = enhance_locally(img, scale, enhancement)
                result_img.save(result_path, 'JPEG', quality=95)
                method_used = f"local_fallback ({local_ai_status} | {hf_status})"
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
