# predict_jump.py
import torch
import numpy as np
import mediapipe as mp
import cv2

# 初始化 MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)


# 模型结构（必须和训练时一样）
class GestureNet(torch.nn.Module):
    def __init__(self, input_size=126, num_classes=2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_size, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# 加载模型
model = GestureNet()
model.load_state_dict(torch.load("gesture_model.pth", map_location="cpu"))
model.eval()


def detect_jump(frame):
    # MediaPipe expects RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        keypoints = []
        for hand in results.multi_hand_landmarks:
            for lm in hand.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

        while len(keypoints) < 126:
            keypoints.extend([0.0])
        keypoints = np.array(keypoints[:126], dtype=np.float32)
        tensor = torch.tensor(keypoints).unsqueeze(0)  # shape: [1, 126]

        with torch.no_grad():
            output = model(tensor)
            pred = output.argmax(dim=1).item()
            return pred == 1  # 1 表示 jump
    return False  # 没检测到手时，默认不跳
