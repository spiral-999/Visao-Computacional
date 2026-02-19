import cv2
import numpy as np
from collections import Counter
CODE_128_B = {
    '212222': ' ', '222122': '!', '222221': '"', '121223': '#', '121322': '$',
    '131222': '%', '122213': '&', '122312': "'", '132212': '(', '221213': ')',
    '221312': '*', '231212': '+', '112232': ',', '122132': '-', '122231': '.',
    '113222': '/', '123122': '0', '123221': '1', '223211': '2', '221132': '3',
    '221231': '4', '213212': '5', '223112': '6', '312131': '7', '311222': '8',
    '321122': '9', '321221': ':', '312212': ';', '322112': '<', '322211': '=',
    '212123': '>', '212321': '?', '232121': '@', '111323': 'A', '131123': 'B',
    '131321': 'C', '112313': 'D', '132113': 'E', '132311': 'F', '211313': 'G',
    '231113': 'H', '231311': 'I', '112133': 'J', '112331': 'K', '132131': 'L',
    '113123': 'M', '113321': 'N', '133121': 'O', '313121': 'P', '211331': 'Q',
    '231131': 'R', '213113': 'S', '213311': 'T', '213131': 'U', '311123': 'V',
    '311321': 'W', '331121': 'X', '312113': 'Y', '312311': 'Z'
}
START_B = '211214'
barcode_path = 'imagens/barcode-code-128.png'
barcode_img = cv2.imread(barcode_path)

if barcode_img is None:
    print(f"Erro ao carregar a imagem em '{barcode_path}'.")
else:
    img_with_result = barcode_img.copy()
    (h, w) = barcode_img.shape[:2]

    roi = barcode_img[10:h-40, 10:w-10]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    scanline_y = int(thresh.shape[0] / 2)
    scanline = thresh[scanline_y]
    
    cv2.line(img_with_result, (10, scanline_y + 10), (w - 10, scanline_y + 10), (0, 0, 255), 1)

    widths = []
    current_run_length = 0
    try:
        first_black_pixel = np.where(scanline == 0)[0][0]
        current_color = 0 
    except IndexError:
        first_black_pixel = 0
        current_color = 255
        
    for pixel_value in scanline[first_black_pixel:]:
        if pixel_value == current_color:
            current_run_length += 1
        else:
            widths.append(current_run_length)
            current_run_length = 1
            current_color = pixel_value
    widths.append(current_run_length)
            
    decoded_text = ""
    try:
        counts = Counter(widths)
        module_width = counts.most_common(1)[0][0]

        normalized_widths = [int(round(w / float(module_width))) for w in widths]
        pattern_string = "".join(map(str, normalized_widths))
        
        if pattern_string.startswith(START_B):
            core_pattern = pattern_string[len(START_B):]
            char_patterns = [core_pattern[i:i+6] for i in range(0, len(core_pattern), 6)]
            
            for pattern in char_patterns:
                if len(pattern) == 6 and pattern in CODE_128_B:
                    decoded_text += CODE_128_B[pattern]
                else:
                    break 
        else:
            decoded_text = "ERRO: Padrão START não encontrado."

    except Exception as e:
        decoded_text = f"ERRO durante a decodificação: {e}"
    cv2.putText(img_with_result, decoded_text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite('barcode_decodificado.jpg', img_with_result)
    print("-> Imagem salva como 'barcode_decodificado_final.jpg'.")
    print("\n--- Leitor de Código de Barras (Método Scanline)  ---")
    print(f"\nUnidade de medida (módulo) calculada: {module_width} pixels (baseado na largura mais comum)")
    print(f"\n====================================")
    print(f"  Texto Decodificado: {decoded_text}")
    print(f"====================================")