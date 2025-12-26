import os
import json
import numpy as np
import time

from vision.procesador_imagen import capturar_imagen_manual
from audio.procesador_audio import obtener_etiqueta_voz
from nucleo.entrenador import ejecutar_entrenamiento, predecir_objeto

DATA_DIR = "data"
VOCAB_PATH = os.path.join(DATA_DIR, "vocabulario.json")

def inicializar():
    os.makedirs(DATA_DIR, exist_ok=True)

def cargar_vocab():
    if os.path.exists(VOCAB_PATH):
        try:
            with open(VOCAB_PATH, 'r') as f: return json.load(f)
        except: return {}
    return {}

def guardar_vocab(vocab):
    with open(VOCAB_PATH, 'w') as f: json.dump(vocab, f)

def nuevo_dato():
    print("\n--- NUEVO DATO ---")
    img = capturar_imagen_manual()
    if img is None: return

    input("Presiona ENTER para hablar...")
    etiqueta = obtener_etiqueta_voz()
    if etiqueta is None: return

    vocab = cargar_vocab()
    if etiqueta not in vocab:
        vocab[etiqueta] = len(vocab)
        guardar_vocab(vocab)
    
    fname = os.path.join(DATA_DIR, f"img_{int(time.time())}_lbl_{vocab[etiqueta]}.npy")
    np.save(fname, img)
    print("Dato guardado.")

def reentrenar():
    print("\n--- RE-ENTRENANDO ---")
    vocab = cargar_vocab()
    exito, mensaje = ejecutar_entrenamiento(DATA_DIR, len(vocab))
    print(mensaje)

def identificar():
    print("\n--- IDENTIFICANDO ---")
    vocab = cargar_vocab()
    while True:
        print("\nCaptura objeto ('q' para salir)...")
        img = capturar_imagen_manual()
        if img is None: break
        
        etiqueta, confianza = predecir_objeto(img, vocab, DATA_DIR)
        if etiqueta:
            print(f">>> ES: {etiqueta.upper()} (Dist: {confianza:.2f})")
        else:
            print(confianza)

if __name__ == "__main__":
    inicializar()
    while True:
        op = input("\n1: Enseñar | 2: Aprender | 3: Identificar | 4: Salir\n> ")
        if op == '1': nuevo_dato()
        elif op == '2': reentrenar()
        elif op == '3': identificar()
        elif op == '4': break