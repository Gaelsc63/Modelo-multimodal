import speech_recognition as sr

def obtener_etiqueta_voz():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        print("Calibrando silencio... (1s)")
        r.adjust_for_ambient_noise(source, duration=1)
        print(">>> ¡DÍ LA ETIQUETA! (ej. 'taza') <<<")
        try:
            audio = r.listen(source, timeout=4, phrase_time_limit=3)
            print("Procesando...")
            texto = r.recognize_google(audio, language="es-ES").lower()
            print(f"Entendido: '{texto}'")
            return texto
        except Exception as e:
            print(f"No entendí: {e}")
            return None