import cv2
import numpy as np

# Настройки (те же, что в основном коде)
stereo = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=64, blockSize=5,
    uniquenessRatio=10, speckleRange=10, speckleWindowSize=100, disp12MaxDiff=1
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("=== КАЛИБРАТОР КОЭФФИЦИЕНТА ===")
print("1. Поставьте объект на ИЗВЕСТНОЕ расстояние (например, 100 см).")
print("2. Нажмите пробел, чтобы зафиксировать замер.")
print("3. Введите реальное расстояние в см в консоль.")

known_distance_cm = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    
    h, w = frame.shape[:2]
    left = frame[:, :w//2]
    right = frame[:, w//2:]
    
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    
    disparity = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
    
    # Показываем центр кадра для прицеливания
    cv2.circle(left, (w//4, h//2), 5, (0, 255, 0), -1)
    
    cv2.imshow('Calibration', left)
    
    key = cv2.waitKey(1)
    if key == ord(' '): # Пробел для замера
        # Берем значение из центра кадра (или можно добавить клик мышкой)
        d_val = disparity[h//2, w//4]
        print(f"\nЗамеренная диспаратность в центре: {d_val:.2f}")
        
        if d_val > 0:
            try:
                dist_input = float(input("Введите реальное расстояние до объекта (см): "))
                K = dist_input * d_val
                print(f"✅ ВАШ КОЭФФИЦИЕНТ (f * B): {K:.2f}")
                print(f"Вставьте это число в основной код вместо (FOCAL_LENGTH_PX * BASELINE_CM)")
                break
            except ValueError:
                print("Ошибка ввода числа")
        else:
            print("Диспаратность равна 0 (объект слишком далеко или нет текстуры)")

cap.release()
cv2.destroyAllWindows()