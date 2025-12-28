import cv2
import numpy as np
import mediapipe as mp
import os

gesture_name = "idle"
save_path = f"data/{gesture_name}"
os.makedirs(save_path, exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)
idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        keypoints = []

        for hand in results.multi_hand_landmarks:
            for lm in hand.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

        while len(keypoints) < 126:
            keypoints.extend([0.0])  # 补齐到126个维度

        keypoints = np.array(keypoints[:126])
        np.save(os.path.join(save_path, f"{gesture_name}_{idx}.npy"), keypoints)
        print(f"已保存 {gesture_name}_{idx}.npy")
        idx += 1

    # 显示摄像头画面
    cv2.imshow("Collecting Hand Gesture", img)

    # 按 Q 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()