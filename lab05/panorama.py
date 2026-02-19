import cv2
import numpy as np
import sys
import os

# ao rodar use o comando
# python panorama.py imagens/img1.jpg imagens/img2.jpg
# aperte qualquer tecla para avançar 

def criar_panorama(imagem_a, imagem_b, nome_descritor, contagem_min_matches=10, limiar_razao=0.75):
    print(f"\n[INFO] Usando o descritor: {nome_descritor}")
    cinza_a = cv2.cvtColor(imagem_a, cv2.COLOR_BGR2GRAY)
    cinza_b = cv2.cvtColor(imagem_b, cv2.COLOR_BGR2GRAY)

    if nome_descritor == "SIFT":
        detector = cv2.SIFT_create()
    elif nome_descritor == "SURF":
        detector = cv2.xfeatures2d.SURF_create()
    elif nome_descritor == "KAZE":
        detector = cv2.KAZE_create()
    elif nome_descritor == "AKAZE":
        detector = cv2.AKAZE_create()
    elif nome_descritor == "ORB":
        detector = cv2.ORB_create(nfeatures=2000)
    elif nome_descritor == "BRISK":
        detector = cv2.BRISK_create()
    else:
        print(f"[ERRO] Descritor '{nome_descritor}' não é suportado.")
        return None, None

    (kps_a, features_a) = detector.detectAndCompute(cinza_a, None)
    (kps_b, features_b) = detector.detectAndCompute(cinza_b, None)

    print(f"[INFO] Pontos-chave em Imagem A: {len(kps_a)}, Imagem B: {len(kps_b)}")

    if nome_descritor in ["SIFT", "SURF", "KAZE"]:
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    raw_matches = matcher.knnMatch(features_a, features_b, k=2)
    print(f"[INFO] Matches brutos encontrados: {len(raw_matches)}")

    good_matches = []
    for m, n in raw_matches:
        if m.distance < limiar_razao * n.distance:
            good_matches.append(m)

    print(f"[INFO] Matches após filtro (ratio test): {len(good_matches)}")

    img_matches = cv2.drawMatches(imagem_a, kps_a, imagem_b, kps_b, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    if len(good_matches) > contagem_min_matches:
        pts_a = np.float32([kps_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts_b = np.float32([kps_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        (H, mask) = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, 5.0)

        (h_a, w_a) = imagem_a.shape[:2]
        resultado = cv2.warpPerspective(imagem_b, H, (w_a + imagem_b.shape[1], h_a))
        resultado[0:h_a, 0:w_a] = imagem_a

        return resultado, img_matches
    else:
        print(f"[AVISO] Não foram encontradas correspondências suficientes.")
        return None, img_matches

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Uso correto: python gerar_panorama.py <caminho_imagem_esquerda> <caminho_imagem_direita>")
        sys.exit(1)

    caminho_img1 = sys.argv[1]
    caminho_img2 = sys.argv[2]

    img1 = cv2.imread(caminho_img1)
    img2 = cv2.imread(caminho_img2)

    if img1 is None or img2 is None:
        print("[ERRO] Não foi possível carregar uma ou ambas as imagens. Verifique os caminhos.")
        sys.exit(1)

    output_dir = "resultados"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Os resultados serão salvos na pasta '{output_dir}/'")
    descritores_para_testar = ["SIFT", "KAZE", "AKAZE", "ORB", "BRISK"] # "SURF" foi removido

    print("- Pressione qualquer tecla para avançar para o próximo descritor -")

    for descritor in descritores_para_testar:
        (panorama, visualizacao_matches) = criar_panorama(img1.copy(), img2.copy(), descritor)

        if visualizacao_matches is not None:
            caminho_matches = os.path.join(output_dir, f"pontos_correspondentes_{descritor}.jpg")
            cv2.imwrite(caminho_matches, visualizacao_matches)

        if panorama is not None:
            cinza_pano = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(cinza_pano, 1, 255, cv2.THRESH_BINARY)
            contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            panorama_final = panorama
            if contornos:
                maior_contorno = max(contornos, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(maior_contorno)
                panorama_final = panorama[y:y + h, x:x + w]
            
            caminho_resultado = os.path.join(output_dir, f"panorama_{descritor}.jpg")
            cv2.imwrite(caminho_resultado, panorama)
            print(f"-> Imagens para '{descritor}' salvas em '{output_dir}/'")

            h_pano, w_pano = panorama_final.shape[:2]
            if h_pano > 800:
                razao = 800 / h_pano
                panorama_final = cv2.resize(panorama, (int(w_pano * razao), int(h_pano * razao)))
            
            cv2.imshow(f"Panorama com {descritor}", panorama)
            cv2.imshow("Visualizacao dos Matches", visualizacao_matches)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print(f"-> FALHA ao gerar panorama para '{descritor}'. Imagem dos matches foi salva.")
            if visualizacao_matches is not None:
                 cv2.imshow(f"Visualizacao Matches (Falha) - {descritor}", visualizacao_matches)
                 cv2.waitKey(0)
                 cv2.destroyAllWindows()

    print("\nProcesso concluído.")