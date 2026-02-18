# PixelAI — Melhoria de Imagens com IA

Site Flask que usa IA para melhorar a qualidade de imagens.

## 🤖 Modelo de IA Utilizado

**Swin2SR** via Hugging Face Inference API (gratuito, sem API key necessária)
- Modelo: `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr`
- Especializado em super-resolução de imagens reais
- Fallback automático para aprimoramento local (LANCZOS + filtros PIL) caso o modelo esteja carregando

## 🚀 Como Rodar

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Iniciar o servidor
python app.py

# 3. Abrir no navegador
# http://localhost:5000
```

## ✨ Funcionalidades

- Upload de imagens (PNG, JPG, JPEG, WEBP, BMP)
- Super-resolução via IA (Swin2SR no Hugging Face)
- Fallback local com LANCZOS + filtros avançados
- Escala: 2×, 3×, 4×
- Nível de aprimoramento: Suave, Médio, Forte
- Comparação lado a lado (original vs aprimorada)
- Download da imagem aprimorada
- Interface moderna e responsiva
