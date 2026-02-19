import cv2
import numpy as np

img_path = 'imagens/placas-transito.jpg'
img = cv2.imread(img_path)

octogono_cor = (0, 255, 0) 
losangulo_cor = (0, 255, 0) 
circulo_cor = (0, 255, 0)
if img is None:
    print(f"Erro: Não foi possível carregar a imagem em '{img_path}'.")
else:
    output_circulos = img.copy()
    output_octogonos = img.copy()
    output_losangos = img.copy()
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    print("Etapa 1: Detectando placas circulares")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blurred = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        gray_blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=70,
        param1=100, param2=35, minRadius=20, maxRadius=80
    )
    # faixas de cor
    lower_red1 = np.array([0, 80, 80]); upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 80, 80]); upper_red2 = np.array([180, 255, 255])
    lower_white = np.array([0, 0, 160]); upper_white = np.array([180, 70, 255])
    red_mask = cv2.inRange(hsv_img, lower_red1, upper_red1) + cv2.inRange(hsv_img, lower_red2, upper_red2)
    valid_circles_to_erase = []
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            center = (i[0], i[1]); radius = i[2]
            mask_borda = np.zeros(img.shape[:2], dtype="uint8")
            cv2.circle(mask_borda, center, radius, 255, int(radius * 0.3))
            mask_interior = np.zeros(img.shape[:2], dtype="uint8")
            cv2.circle(mask_interior, center, int(radius * 0.7), 255, -1)
            red_mask_borda = cv2.inRange(cv2.bitwise_and(hsv_img, hsv_img, mask=mask_borda), lower_red1, upper_red1) + \
                             cv2.inRange(cv2.bitwise_and(hsv_img, hsv_img, mask=mask_borda), lower_red2, upper_red2)
            red_pixels = cv2.countNonZero(red_mask_borda)
            total_pixels_borda = cv2.countNonZero(mask_borda)
            red_percentage = (red_pixels / total_pixels_borda) * 100 if total_pixels_borda > 0 else 0
            white_mask_interior = cv2.inRange(cv2.bitwise_and(hsv_img, hsv_img, mask=mask_interior), lower_white, upper_white)
            white_pixels = cv2.countNonZero(white_mask_interior)
            total_pixels_interior = cv2.countNonZero(mask_interior)
            white_percentage = (white_pixels / total_pixels_interior) * 100 if total_pixels_interior > 0 else 0
            if red_percentage > 40 and white_percentage > 50:
                cv2.circle(output_circulos, center, radius, circulo_cor, 3)
                valid_circles_to_erase.append((center, radius))
    cv2.imwrite('placas_circulares.jpg', output_circulos)
    print("-> Imagem 'placas_circulares.jpg' salva.")

    print("Etapa 2: Removendo círculos da máscara e detectando octógonos")
    for center, radius in valid_circles_to_erase:
        cv2.circle(red_mask, center, radius, (0, 0, 0), -1)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        if cv2.contourArea(cnt) > 1000:
            perimeter = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * perimeter, True)
            if len(approx) == 8:
                cv2.drawContours(output_octogonos, [approx], -1, octogono_cor, 3)

    cv2.imwrite('placas_octogonais.jpg', output_octogonos)
    print("-> Imagem 'placas_octogonais.jpg' salva com a nova cor.")

    print("Etapa 3: Detectando placas losangulares")
    lower_yellow = np.array([20, 100, 100]); upper_yellow = np.array([30, 255, 255])
    yellow_mask = cv2.inRange(hsv_img, lower_yellow, upper_yellow)
    edges_yellow = cv2.Canny(yellow_mask, 50, 150)
    lines_yellow = cv2.HoughLinesP(edges_yellow, 1, np.pi/180, threshold=30, minLineLength=30, maxLineGap=10)
    if lines_yellow is not None:
        for line in lines_yellow:
            x1, y1, x2, y2 = line[0]
            cv2.line(output_losangos, (x1, y1), (x2, y2), losangulo_cor, 3)
            
    cv2.imwrite('placas_losangulares.jpg', output_losangos)
    print("-> Imagem 'placas_losangulares.jpg' salva.")