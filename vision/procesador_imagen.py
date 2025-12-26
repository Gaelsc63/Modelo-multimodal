import cv2
import numpy as np

def capturar_imagen_manual(ancho=128, alto=128):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): return None
    
    print("Alinea en VERDE. 'c': Capturar | 'q': Salir")
    imagen_final = None
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        cx, cy = w//2, h//2
        
        x1, y1 = cx - ancho//2, cy - alto//2
        x2, y2 = cx + ancho//2, cy + alto//2
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imshow("Captura Manual", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('c'):
            recorte = frame[y1:y2, x1:x2]
            # Pre-procesar para PyTorch (C, H, W) y normalizar
            img = cv2.resize(recorte, (ancho, alto))
            img = img.astype(np.float32) / 255.0
            imagen_final = np.transpose(img, (2, 0, 1))
            break
        elif cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    # Espera breve para cerrar ventanas
    for i in range(5): cv2.waitKey(1)
    return imagen_final