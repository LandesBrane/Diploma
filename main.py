#  Распознаем объекты --> min расстояние до них --> человек ли?
import cv2
import numpy as np

# ==========================================
# 1. ПАРАМЕТРЫ КАМЕРЫ (НУЖНА КАЛИБРОВКА!)
# ==========================================
# Эти значения примерные для LS1M02. Для точности нужно калибровать шахматной доской.
BASELINE_CM = 8.0        # База (расстояние между центрами объективов) в см
FOCAL_LENGTH_PX = 700.0  # Фокусное расстояние в пикселях (зависит от разрешения)

# ==========================================
# 2. НАСТРОЙКИ СТЕРЕО-АЛГОРИТМА (SGBM)
# ==========================================
# StereoSGBM работает лучше, чем StereoBM, но медленнее
min_disp = 0
max_disp = 64  # Должно быть кратно 16. Увеличьте для близких объектов
block_size = 5
uniqueness_ratio = 10
speckle_range = 10
speckle_window_size = 100
disp12_max_diff = 1

stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=max_disp,
    blockSize=block_size,
    uniquenessRatio=uniqueness_ratio,
    speckleRange=speckle_range,
    speckleWindowSize=speckle_window_size,
    disp12MaxDiff=disp12_max_diff,
    P1=8 * 3 * block_size * block_size,
    P2=32 * 3 * block_size * block_size
)

# ==========================================
# 3. ЗАХВАТ ВИДЕО
# ==========================================
cap = cv2.VideoCapture(1) # Может быть 0, 1 или 2
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Ошибка: Камера не найдена")
    exit()

# Переменные для клика мышкой
mouse_x, mouse_y = 0, 0
depth_at_cursor = 0

def mouse_callback(event, x, y, flags, param):
    global mouse_x, mouse_y, depth_at_cursor
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_x, mouse_y = x, y
        # Получаем значение глубины из карты диспаратности
        # Важно: карта глубины имеет размер как левый кадр (1280x720)
        if 0 <= y < disparity.shape[0] and 0 <= x < disparity.shape[1]:
            d = disparity[y, x]
            if d > 0:
                # Формула: Z = (f * B) / d
                depth_at_cursor = (FOCAL_LENGTH_PX * BASELINE_CM) / d
            else:
                depth_at_cursor = 0

cv2.namedWindow('Left View')
cv2.setMouseCallback('Left View', mouse_callback)

print("Нажмите 'q' для выхода. Кликните по объекту для измерения расстояния.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 4. РАЗДЕЛЕНИЕ КАДРА (Left / Right)
    # LS1M02 выдает 2560x720, где слева и справа по 1280x720
    height, width = frame.shape[:2]
    mid = width // 2
    
    left_frame = frame[:, :mid]
    right_frame = frame[:, mid:]

    # Конвертация в оттенки серого (нужно для стерео)
    left_gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)

    # 5. ВЫЧИСЛЕНИЕ ДИСПАРАТНОСТИ
    disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
    
    # 6. ВИЗУАЛИЗАЦИЯ
    # Нормализуем карту диспаратности для отображения (0-255)
    disp_norm = cv2.normalize(disparity, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    disp_color = cv2.applyColorMap(disp_norm.astype(np.uint8), cv2.COLORMAP_JET)

    # Отображение расстояния при клике
    info_text = f"Dist: {depth_at_cursor:.1f} cm" if depth_at_cursor > 0 else "Dist: N/A"
    cv2.putText(left_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.circle(left_frame, (mouse_x, mouse_y), 5, (0, 0, 255), -1)

    cv2.imshow('Left View', left_frame)
    cv2.imshow('Disparity Map', disp_color)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()