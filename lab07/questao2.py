import sys
import cv2
import time
import numpy as np
import os

# --- CONFIGURAÇÕES DE USO ---
# ALTERE para 'imagem' ou 'video' abaixo
# APERTE QUALQUER TECLA DO TECLADO

MODO = 'video' # 'imagem' carrega tudo da página /images, aperte qualquer coisa do teclado para avançar
# altere para 'video' acima para usar a webcam

PASTA_IMAGENS = 'images/'
RESOLUTIONS_TO_TEST = [
    (854, 480),
    (1280, 720),
    (1920, 1080)
]
try:
    HAAR_PATH = cv2.data.haarcascades
    face_detector = cv2.CascadeClassifier(HAAR_PATH + 'haarcascade_frontalface_default.xml')
    left_eye_detector = cv2.CascadeClassifier(HAAR_PATH + 'haarcascade_lefteye_2splits.xml')
    right_eye_detector = cv2.CascadeClassifier(HAAR_PATH + 'haarcascade_righteye_2splits.xml')
    mouth_detector = cv2.CascadeClassifier(HAAR_PATH + 'haarcascade_smile.xml')

    if face_detector.empty() or left_eye_detector.empty() or right_eye_detector.empty() or mouth_detector.empty():
        raise IOError("Não foi possível carregar um ou mais classificadores HaarCascade.")
except IOError as e:
    print(e)
    sys.exit(1)

print("Modelos carregados com sucesso.")
def processar_frame(frame, resolution):
    width, height = resolution
    resized_image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    img_gray = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(img_gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(resized_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        face_roi_gray = img_gray[y:y+h, x:x+w]
        face_roi_color = resized_image[y:y+h, x:x+w]

        left_eyes = left_eye_detector.detectMultiScale(face_roi_gray, 1.1, minNeighbors=20)
        for (ex, ey, ew, eh) in left_eyes:
            cv2.rectangle(face_roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

        right_eyes = right_eye_detector.detectMultiScale(face_roi_gray, 1.1, minNeighbors=20)
        for (ex, ey, ew, eh) in right_eyes:
            cv2.rectangle(face_roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 255), 2)
        
        mouths = mouth_detector.detectMultiScale(face_roi_gray, 1.8, minNeighbors=20)
        for (mx, my, mw, mh) in mouths:
             cv2.rectangle(face_roi_color, (mx, my), (mx+mw, my+mh), (0, 0, 255), 2)
    
    return resized_image
if MODO == 'imagem':
    print(f"\nIniciando testes com imagens da pasta: '{PASTA_IMAGENS}'")
    
    if not os.path.isdir(PASTA_IMAGENS):
        print(f"Erro: A pasta '{PASTA_IMAGENS}' não foi encontrada. Verifique se ela existe dentro de 'lab07'.")
        sys.exit(1)

    image_files = [f for f in os.listdir(PASTA_IMAGENS) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"Nenhuma imagem encontrada em '{PASTA_IMAGENS}'.")
        sys.exit(1)

    for image_file in image_files:
        image_path = os.path.join(PASTA_IMAGENS, image_file)
        base_image = cv2.imread(image_path)

        if base_image is None:
            print(f"Erro: Não foi possível ler a imagem em '{image_path}'.")
            continue

        print(f"\n--- Processando '{image_file}' ---")
        
        for resolution in RESOLUTIONS_TO_TEST:
            resolution_str = f"{resolution[0]}x{resolution[1]}"
            print(f"Testando resolução: {resolution_str}...")

            processed_image = processar_frame(base_image.copy(), resolution)
            
            window_title = f'Resultado para {resolution_str} - {image_file}'
            cv2.imshow(window_title, processed_image)
            cv2.waitKey(0)
            cv2.destroyWindow(window_title)
elif MODO == 'video':
    print("\nIniciando detecção via webcam. Pressione 'q' para sair.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro: Não foi possível abrir a webcam.")
        sys.exit(1)

    display_resolution = RESOLUTIONS_TO_TEST[1]
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = processar_frame(frame, display_resolution)
        cv2.imshow(f'Deteccao Facial Completa - {display_resolution[0]}x{display_resolution[1]}', processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

print("\nProcesso concluído.")