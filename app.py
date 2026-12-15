import io
import numpy as np
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

UMBRAL = 0.70

# 1) Cargar el modelo y las clases
interprete = Interpreter(model_path="modelo_papa.tflite")
interprete.allocate_tensors()
entrada = interprete.get_input_details()[0]
salida = interprete.get_output_details()[0]

with open("clases.txt") as archivo:
    clases = archivo.read().splitlines()

app = FastAPI()


# 2) Mensaje para comprobar que la API está encendida
@app.get("/")
def inicio():
    return {"mensaje": "API de diagnóstico de hojas de papa"}


# 3) Diagnosticar una foto
@app.post("/predict")
async def predecir(foto: UploadFile = File(...)):
    datos = await foto.read()
    img = Image.open(io.BytesIO(datos)).convert("RGB")
    img = img.resize((224, 224), Image.BILINEAR)
    x = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

    interprete.set_tensor(entrada["index"], x)
    interprete.invoke()
    probs = interprete.get_tensor(salida["index"])[0]

    i = int(np.argmax(probs))
    confianza = float(probs[i])

    return {
        "clase": clases[i],
        "confianza": round(confianza, 4),
        "valida": confianza >= UMBRAL,
    }