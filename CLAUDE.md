# Instrucciones para Claude Code en el portátil MSI (RTX 4050)

Estás en el portátil con GPU de la **Persona A** de la Práctica 3 de Aprendizaje Automático II
(U-Net). Tu trabajo es **preparar el entorno y lanzar los entrenamientos** para que sigan
corriendo mientras el usuario no está, y al terminar **subir los resultados**.
Responde al usuario en español.

## Qué está hecho ya (no lo rehagas)

Todo el código está escrito y probado en un Mac (CPU), con una prueba rápida del plan completo
y un entrenamiento real de 50 épocas con c0=16 (IoU en test del 93,3 %):

- `src/modelos.py`: la U-Net de las diapositivas 8-11 del profesor. La completa tiene **31.043.521 parámetros**.
- `src/dataset.py`, `src/metricas.py`, `src/visualizacion.py`: código del notebook del profesor
  (`Ejemplo_AA2_U_Net_Mínimo_pub.ipynb`) con rutas locales.
- `src/entrenar.py`: el bucle de entrenamiento del profesor para una configuración.
- `src/experimentos.py`: el plan completo, de 65 entrenamientos (13 configuraciones × 5 semillas, de la 42 a la 46).
- `src/comprobar.py`: comprobaciones previas y estimación del tiempo.
- El reparto con el compañero (Persona B, sin GPU), que hará el análisis, las figuras y la memoria
  a partir de `resultados/`, está en `reparto_practica3.pdf`.
- El usuario te pasa a mano los documentos de referencia (enunciado, presentación del profesor,
  notebook original y PDF del reparto). Si los guardas en el repo, ponlos en `docs/`, que está
  en `.gitignore`: **no se suben a GitHub**.

## Reglas

- **No cambies** el modelo, los hiperparámetros (Adam lr=1e-3, wd=1e-5, 50 épocas, batch 2, 512x512)
  ni el plan de experimentos. Se quiere algo "casero" y fiel a los recursos del profesor:
  nada de AMP, *data augmentation*, schedulers ni experimentos extra.
- Si algo falla, **arregla solo lo imprescindible** para que funcione en Windows/CUDA y explica el cambio al usuario.
- Nunca subas `*.pth` (ya están en `.gitignore`).

## Pasos

### 1. Actualizar el repo
```
git pull
```

### 2. Entorno Python con CUDA
1. `nvidia-smi`: comprueba que se ve la RTX 4050 y apunta la versión de CUDA del driver.
2. Crea el venv en la raíz del repo: `python -m venv .venv` y actívalo
   (PowerShell: `.venv\Scripts\Activate.ps1`; Git Bash: `source .venv/Scripts/activate`).
3. Instala **primero** PyTorch con CUDA, eligiendo el índice compatible con el driver según
   https://pytorch.org/get-started/locally/ (por ejemplo
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`).
   Si instalas antes `requirements.txt`, en Windows se instala la versión de CPU.
4. `pip install -r requirements.txt`
5. Comprueba: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` tiene que dar `True`.

### 3. Comprobaciones
```
python -X utf8 src/comprobar.py
```
Tiene que terminar con `TODO OK`. Dile al usuario la **estimación de tiempo** del plan y la VRAM de pico
de la red completa. Si la VRAM no cabe en 6 GB (error *out of memory*), avisa al usuario **antes**
de tocar nada. No bajes el batch size por tu cuenta.

### 4. Prueba rápida (1 época por configuración, ~1-2 min)
```
python -X utf8 src/experimentos.py --prueba
```
Revisa que no haya `resultados_prueba/errores.log`. Esa carpeta está en `.gitignore` y se puede borrar.

### 5. Que el portátil no se duerma
Recuérdale al usuario que lo deje **enchufado**, con el modo de rendimiento de MSI Center y sin
suspensión. Pídele permiso antes de cambiar la configuración de energía; con su permiso:
```
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```
Si va a cerrar la tapa, tiene que configurar que "al cerrar la tapa (enchufado)" el portátil **no haga nada**.

### 6. Lanzar el plan completo
```
mkdir logs
python -X utf8 -u src/experimentos.py > logs/experimentos.log 2>&1
```
Lánzalo en segundo plano y comprueba que el log avanza (se ve `[1/65]`, `Epoch 01/50`…).
El script es **reanudable**: salta lo que ya tiene `metricas.json`. Si se corta (por un reinicio o
porque se cerró la sesión), basta con volver a lanzar el mismo comando. Para ver el progreso:
`python src/experimentos.py --listar` (marca `[hecho]`).

Orden de ejecución: primero las 13 configuraciones con la semilla 42 (de esas se guardan la figura en
`resultados/figuras/`, `pred.npz` y los pesos), luego todas con la 43, etc.

### 7. Al terminar
1. `python src/experimentos.py --listar` tiene que dar las 65 como `[hecho]` y no debe existir
   `resultados/errores.log`. Si existe, léelo, cuéntaselo al usuario y relanza solo lo que falló
   (vuelve a ejecutar el mismo comando).
2. Lee `resultados/resumen/tabla_resumen.md` y haz al usuario un resumen breve: IoU de la red completa,
   a partir de qué c0 se degrada y qué ablación de skips afecta más.
3. Sube los resultados (el usuario autoriza este commit y push a `main`, solo de `resultados/`):
   ```
   git pull
   git add resultados/
   git commit -m "Resultados de los experimentos (RTX 4050)"
   git push
   ```
   Comprueba con `git status` que no se ha colado ningún `.pth`.

## Qué genera (para el compañero)

Ver `resultados/LEEME.md`. En resumen:
```
resultados/
  resumen/       resumen.csv, tabla_resumen.md, arquitectura_unet.txt
  figuras/       segmentaciones de cada configuración (semilla 42) y de los casos raros
  1_unet_completa/semilla_XX/
  2_reduccion_canales/c0_XX/semilla_XX/
  3_ablacion_skips/<skips>_<descripción>/semilla_XX/
  4_casos_raros/
      cada semilla_XX: metricas.json, historial.csv (+ pred.npz y pesos.pth en la 42; los .pth NO se suben)
```
El notebook principal es `Practica3_UNet.ipynb`: lee de `resultados/` y no entrena nada.
