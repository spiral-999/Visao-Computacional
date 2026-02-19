import sys
import cv2
import time
import numpy as np
import os

# --- CONFIGURAÇÕES DE USO ---
# ALTERE para imagem ou video abaixo
# APERTE QUALQUER TECLA DO TECLADO

MODO = 'video'  # 'imagem' carrega tudo da página /images, aperte qualquer coisa do teclado para avançar
# altere para 'video' acima para usar a webcam

PASTA_IMAGENS = 'images/'

RESOLUTIONS_TO_TEST = [
    (640, 480),
    (1280, 720),
    (1920, 1080)
]
RUNS_PER_RESOLUTION = 50 

try:
    model_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    detector = cv2.CascadeClassifier(model_path)
    if detector.empty():
        raise IOError("Não foi possível carregar o classificador HaarCascade.")
except IOError as e:
    print(e)
    sys.exit(1)
print("Detector de faces carregado com sucesso.")
def processar_imagem(frame, resolution):
    width, height = resolution
    resized_image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    img_gray = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
    
    faces = detector.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(resized_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

    info_text = f"Resolucao: {width}x{height} | Rostos: {len(faces)}"
    cv2.putText(resized_image, info_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    return resized_image, len(faces)

def medir_desempenho(frame, resolution):
    width, height = resolution
    resized_image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    img_gray = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)
    
    total_time_for_resolution = 0
    for _ in range(RUNS_PER_RESOLUTION):
        start_time = time.time()
        detector.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        end_time = time.time()
        total_time_for_resolution += (end_time - start_time)
        
    average_time_ms = (total_time_for_resolution / RUNS_PER_RESOLUTION) * 1000
    return f"{width}x{height}", average_time_ms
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
        execution_times = []
        
        for resolution in RESOLUTIONS_TO_TEST:
            res_str, avg_time = medir_desempenho(base_image, resolution)
            execution_times.append((res_str, avg_time))
            print(f"  -> Resolução: {res_str} | Tempo médio de detecção: {avg_time:.2f} ms")

            processed_image, num_faces = processar_imagem(base_image, resolution)
            window_title = f'Resultado para {res_str} - {image_file}'
            cv2.imshow(window_title, processed_image)
            cv2.waitKey(0)
            cv2.destroyWindow(window_title)

        if execution_times:
            print(f"\nTabela de Tempos de Execução para '{image_file}':\n")
            print("=" * 45)
            print(f"| {'Resolução':<20} | {'Tempo Médio (ms)':<20} |")
            print("-" * 45)
            for res, avg_time in execution_times:
                print(f"| {res:<20} | {avg_time:<20.2f} |")
            print("=" * 45)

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

        processed_frame, _ = processar_imagem(frame, display_resolution)
        cv2.imshow(f'Deteccao de Rosto - {display_resolution[0]}x{display_resolution[1]}', processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

print("\nProcesso concluído.")