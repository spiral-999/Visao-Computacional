import cv2
import numpy as np
import matplotlib.pyplot as plt
from random import randrange

try:
    image1_orig = cv2.imread("images/ventilador1.jpg")
    image2_orig = cv2.imread("images/ventilador2.jpg")
    image3_orig = cv2.imread("images/ventilador3.jpg")
except cv2.error as e:
    print(f"Erro ao carregar imagem: {e}")
    print("Verifique se os caminhos para 'image1.jpg', 'image2.jpg' e 'image3.jpg' estão corretos.")
    exit()

def resize_image(image, scale=0.5):
    h, w = image.shape[:2]
    return cv2.resize(image, (int(w * scale), int(h * scale)))

image1 = resize_image(image1_orig)
image2 = resize_image(image2_orig)
image3 = resize_image(image3_orig)

img1_gray = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
img2_gray = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
img3_gray = cv2.cvtColor(image3, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()

kp1, des1 = sift.detectAndCompute(img1_gray, None)
kp2, des2 = sift.detectAndCompute(img2_gray, None)
kp3, des3 = sift.detectAndCompute(img3_gray, None)


bf = cv2.BFMatcher()

def find_good_matches(des_a, des_b):
    matches = bf.knnMatch(des_a, des_b, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good

def calculate_homography(good_matches, kp_a, kp_b):
    if len(good_matches) < 4:
        raise AssertionError("Não há keypoints suficientes para encontrar a homografia.")
    src_pts = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return matrix
matches_2_to_1 = find_good_matches(des2, des1)
H_2_to_1 = calculate_homography(matches_2_to_1, kp2, kp1)
matches_3_to_1 = find_good_matches(des3, des1)
H_3_to_1 = calculate_homography(matches_3_to_1, kp3, kp1)
h1, w1 = img1_gray.shape
h2, w2 = img2_gray.shape
h3, w3 = img3_gray.shape

corners_img1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
corners_img2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
corners_img3 = np.float32([[0, 0], [0, h3], [w3, h3], [w3, 0]]).reshape(-1, 1, 2)


corners_img2_transformed = cv2.perspectiveTransform(corners_img2, H_2_to_1)
corners_img3_transformed = cv2.perspectiveTransform(corners_img3, H_3_to_1)
all_corners = np.concatenate((corners_img1, corners_img2_transformed, corners_img3_transformed), axis=0)
x_min, y_min = np.int32(all_corners.min(axis=0).ravel() - 0.5)
x_max, y_max = np.int32(all_corners.max(axis=0).ravel() + 0.5)
translation_dist = [-x_min, -y_min]
H_translation = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0, 0, 1]], dtype=np.float32)

output_size = (x_max - x_min, y_max - y_min)
warped_img1 = cv2.warpPerspective(image1, H_translation, output_size)
warped_img2 = cv2.warpPerspective(image2, H_translation.dot(H_2_to_1), output_size)
warped_img3 = cv2.warpPerspective(image3, H_translation.dot(H_3_to_1), output_size)

panorama = np.where(warped_img1 > 0, warped_img1, warped_img2)
panorama = np.where(warped_img3 > 0, warped_img3, panorama)

cv2.imwrite("panorama_3.jpg", panorama)
print("Panorama salvo com sucesso como 'panorama_manual.jpg'")
cv2.imshow("Panorama Final", panorama)
cv2.waitKey(0)
cv2.destroyAllWindows()
