# PixelAI - Melhoria de Imagens com IA

Site Flask para melhorar a qualidade de imagens com uma cadeia de modelos gratuitos.

## Ordem de processamento (quando `Super-resolucao por IA` estiver ligado)

1. `Restormer` local para deblur (opcional)
2. `Real-ESRGAN` local (gratis)
3. `CodeFormer` para rostos (opcional)
4. `GFPGAN` para rostos (fallback opcional)
5. `Swin2SR` via Hugging Face (gratis, sem chave)
6. Fallback local avancado com Pillow

## Como rodar

```bash
# 1) Instalar dependencias
pip install -r requirements.txt

# 2) Iniciar o servidor
python app.py

# 3) Abrir no navegador
# http://localhost:5000
```

## Como habilitar os modelos locais (Windows)

Baixe os executaveis ncnn (gratis), quando disponiveis:

- Real-ESRGAN ncnn: https://github.com/xinntao/Real-ESRGAN/releases
- CodeFormer ncnn: https://github.com/nihui/codeformer-ncnn-vulkan/releases
- GFPGAN ncnn: https://github.com/nihui/gfpgan-ncnn-vulkan/releases

Coloque na pasta `tools/` com estes nomes:

- `tools/realesrgan-ncnn-vulkan.exe`
- `tools/codeformer-ncnn-vulkan.exe` (opcional)
- `tools/gfpgan-ncnn-vulkan.exe` (opcional)
- `tools/restormer-ncnn-vulkan.exe` (opcional, se voce tiver build)

Alternativa: apontar via variaveis de ambiente.

```powershell
$env:REALESRGAN_EXE="C:\caminho\realesrgan-ncnn-vulkan.exe"
$env:CODEFORMER_EXE="C:\caminho\codeformer-ncnn-vulkan.exe"
$env:GFPGAN_EXE="C:\caminho\gfpgan-ncnn-vulkan.exe"
$env:RESTORMER_EXE="C:\caminho\restormer-ncnn-vulkan.exe"
```

Opcional (modelo do Real-ESRGAN):

```powershell
$env:REALESRGAN_MODEL="realesrgan-x4plus"
```

## Integracao com comandos Python (Restormer/CodeFormer oficial)

Se voce nao tiver executavel ncnn de Restormer/CodeFormer, pode passar um comando via variavel de ambiente.
Use os placeholders `{input}` e `{output}`.

```powershell
$env:RESTORMER_CMD="python .\Restormer\demo.py --input {input} --output {output}"
$env:CODEFORMER_CMD="python .\CodeFormer\inference_codeformer.py -i {input} -o {output}"
```

## Funcionalidades

- Upload (PNG, JPG, JPEG, WEBP, BMP)
- Escalas 2x, 3x e 4x
- Nivel de aprimoramento: Suave, Medio e Forte
- Comparacao lado a lado e download
- Deblur opcional antes do upscale para reduzir borrado
- Fallback automatico quando algum modelo nao estiver disponivel
