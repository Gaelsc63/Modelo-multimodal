import numpy as np
import pyaudio
import os
import pickle
from scipy.spatial.distance import cdist

RATE = 16000
CHUNK = 1024
CHANNELS = 1
FORMAT = pyaudio.paFloat32
RECORD_SECONDS = 1.5  # Palabras cortas

# Carpeta para guardar las "plantillas" (tu base de datos)
DB_PATH = "base_datos_voz.pkl"

# --- 1. EXTRACCIÓN DE CARACTERÍSTICAS (MFCC Simplificado) ---
# Esto convierte el audio crudo en una "huella digital" matemática

def preemphasis(signal, coeff=0.97):
    """Filtro para resaltar frecuencias altas (consonantes)"""
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])

def extraer_features(audio):
    """
    Convierte la onda de sonido en una secuencia de vectores (MFCCs).
    """
    audio = preemphasis(audio)
    
    # 2. Ventaneo (Cortar audio en trozos de 25ms)
    frame_size = int(RATE * 0.025)
    hop_size = int(RATE * 0.010)
    
    num_frames = (len(audio) - frame_size) // hop_size + 1
    features = []
    
    # Ventana Hamming para suavizar bordes
    window = np.hamming(frame_size)
    
    for i in range(num_frames):
        start = i * hop_size
        end = start + frame_size
        frame = audio[start:end] * window
        
        # 3. FFT (Espectro de Frecuencias)
        spectrum = np.fft.rfft(frame)
        power_spectrum = np.abs(spectrum) ** 2
        
        # 4. Banco de Filtros (Simplificado: Logaritmo de la energía)
        # Tomamos el logaritmo para imitar el oído humano
        log_energy = np.log(power_spectrum + 1e-10)
        
        # 5. DCT (Transformada Coseno Discreta) - Simplificada
        # Nos quedamos con los primeros 13 coeficientes. Esto es el "Cepstrum".
        # Es como comprimir el espectro a sus características más básicas.
        mfcc = log_energy[:13] 
        features.append(mfcc)
        
    # Normalización (Cepstral Mean Normalization)
    features = np.array(features)
    features -= (np.mean(features, axis=0) + 1e-8)
    
    return features # Matriz de (Tiempo x 13 características)

# --- 2. EL ALGORITMO DE COMPARACIÓN (DTW - Dynamic Time Warping) ---
# Esta es la pieza clave. Permite comparar "Hooooola" con "Hola".

def calcular_distancia_dtw(secuencia1, secuencia2):
    """
    Calcula la distancia mínima entre dos secuencias de audio de diferente longitud.
    """
    # Matriz de distancias euclidianas entre cada punto de las secuencias
    dist_matrix = cdist(secuencia1, secuencia2, metric='euclidean')
    
    n, m = dist_matrix.shape
    
    # Matriz de costo acumulado (Programación Dinámica)
    cost = np.zeros((n + 1, m + 1))
    cost[:] = np.inf
    cost[0, 0] = 0
    
    # Rellenar la matriz buscando el camino más corto
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = dist_matrix[i-1, j-1] + min(
                cost[i-1, j],    # Inserción
                cost[i, j-1],    # Eliminación
                cost[i-1, j-1]   # Coincidencia
            )
            
    # La distancia final normalizada por la longitud
    return cost[n, m] / (n + m)

# --- 3. FUNCIONES DE HARDWARE Y GESTIÓN ---

def grabar_audio():
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK)
    
    print("\n¡HABLA AHORA!...")
    frames = []
    for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
        data = stream.read(CHUNK)
        frames.append(np.frombuffer(data, dtype=np.float32))
    
    print("Grabación terminada.")
    stream.stop_stream()
    stream.close()
    p.terminate()
    return np.hstack(frames)

def cargar_bd():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, 'rb') as f: return pickle.load(f)
    return {}

def guardar_bd(bd):
    with open(DB_PATH, 'wb') as f: pickle.dump(bd, f)


def entrenar_palabra():
    etiqueta = input("\nEscribe la palabra que vas a grabar (ej. 'Luz'): ").upper()
    input(f"Presiona ENTER y di '{etiqueta}' claro y fuerte...")
    
    audio = grabar_audio()
    features = extraer_features(audio) # Convertimos a matemáticas
    
    bd = cargar_bd()
    if etiqueta not in bd:
        bd[etiqueta] = []
    
    # Guardamos la matriz de características como una "Plantilla"
    bd[etiqueta].append(features)
    guardar_bd(bd)
    print(f"Plantilla para '{etiqueta}' guardada.")

def reconocer_palabra():
    bd = cargar_bd()
    if not bd:
        print("Base de datos vacía. Entrena primero.")
        return

    input("\nPresiona ENTER y di una de las palabras guardadas...")
    audio = grabar_audio()
    features_input = extraer_features(audio)
    
    mejor_palabra = None
    menor_distancia = float('inf')
    
    print("\nComparando con la base de datos...")
    
    # Comparamos la entrada contra TODAS las plantillas guardadas
    for etiqueta, lista_plantillas in bd.items():
        for plantilla in lista_plantillas:
            # Aquí ocurre la magia del DTW
            dist = calcular_distancia_dtw(features_input, plantilla)
            print(f" - Distancia contra '{etiqueta}': {dist:.2f}")
            
            if dist < menor_distancia:
                menor_distancia = dist
                mejor_palabra = etiqueta
    
    UMBRAL = 2.5 
    if menor_distancia < UMBRAL:
        print(f"\n>>> TEXTO DETECTADO: '{mejor_palabra}' (Confianza: {menor_distancia:.2f})")
    else:
        print("\n>>> No entendí (Ninguna coincidencia cercana).")

if __name__ == "__main__":
    while True:
        print("\n--- RECONOCIMIENTO DE VOZ MANUAL (DTW) ---")
        print("1. Entrenar nueva palabra (Guardar plantilla)")
        print("2. Reconocer palabra (Speech-to-Text)")
        print("3. Salir")
        
        op = input("Opción: ")
        if op == '1': entrenar_palabra()
        elif op == '2': reconocer_palabra()
        elif op == '3': break