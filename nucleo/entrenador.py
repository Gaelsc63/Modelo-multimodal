import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import glob

from nucleo.modelo import TorreVisual, TorreTexto, PerdidaContrastiva

NOMBRE_MODELO = "cerebro_entrenado.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ejecutar_entrenamiento(data_dir, vocab_len):
    print(f"--- Iniciando motor de entrenamiento en {device} ---")
    ruta_modelo_completa = os.path.join(data_dir, NOMBRE_MODELO)
    
    archivos = glob.glob(f"{data_dir}/*.npy")
    if len(archivos) < 2:
        return False, "Pocos datos para entrenar."

    # Instanciar
    visual = TorreVisual().to(device)
    texto = TorreTexto(vocab_len + 1).to(device)
    criterio = PerdidaContrastiva(margen=1.5).to(device)
    # Entrenamos ambas torres a la vez
    optimizer = optim.Adam(list(visual.parameters()) + list(texto.parameters()), lr=0.001)

    visual.train()
    texto.train()

    print(f"Entrenando con {len(archivos)} muestras...")
    
    for epoca in range(15):
        loss_acumulada = 0
        np.random.shuffle(archivos)
        
        for f in archivos:
            # Cargar imagen y etiqueta del nombre del archivo
            img = np.load(f)
            id_lbl = int(f.split("_lbl_")[1].split(".")[0])
            
            t_img = torch.tensor(img).unsqueeze(0).to(device)
            t_lbl = torch.tensor([id_lbl]).to(device)
            
            optimizer.zero_grad()
            v_vec = visual(t_img)
            t_vec = texto(t_lbl)
            
            # Enseñamos que esta imagen VA con este texto
            loss = criterio(v_vec, t_vec, etiqueta=1)
            loss.backward()
            optimizer.step()
            loss_acumulada += loss.item()
            
    torch.save({'v': visual.state_dict(), 't': texto.state_dict()}, ruta_modelo_completa)
    return True, f"Entrenamiento finalizado. Error final: {loss_acumulada:.4f}"

def predecir_objeto(img_array, vocabulario, data_dir):
    ruta_modelo_completa = os.path.join(data_dir, NOMBRE_MODELO)
    if not os.path.exists(ruta_modelo_completa):
        return None, "Cerebro no encontrado."

    # Cargar
    checkpoint = torch.load(ruta_modelo_completa)
    visual = TorreVisual().to(device)
    texto = TorreTexto(len(vocabulario) + 1).to(device)
    visual.load_state_dict(checkpoint['v'])
    texto.load_state_dict(checkpoint['t'])
    visual.eval()

    # Crear memoria de conceptos
    memoria = {}
    with torch.no_grad():
        for word, idx in vocabulario.items():
            t_idx = torch.tensor([idx]).to(device)
            memoria[word] = texto(t_idx)

    # Ver imagen nueva
    t_img = torch.tensor(img_array).unsqueeze(0).to(device)
    
    mejor_palabra = "?"
    menor_dist = 999.0

    with torch.no_grad():
        vec_visto = visual(t_img)
        for word, vec_concepto in memoria.items():
            dist = F.pairwise_distance(vec_visto, vec_concepto).item()
            if dist < menor_dist:
                menor_dist = dist
                mejor_palabra = word
                
    return mejor_palabra, menor_dist