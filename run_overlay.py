
import cv2
import torch
import numpy as np
import mss
import win32gui
import win32con
import time
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

MODEL_PATH = "mobilenet_video_classifier.pth"
CONF_THRESHOLD = 0.13
ENEMY_LABEL = 1

sct = mss.mss()
monitor = sct.monitors[1]
W, H = monitor["width"], monitor["height"]

# Load model (your working one)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = fasterrcnn_mobilenet_v3_large_320_fpn(pretrained=False)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 5)
state = torch.load(MODEL_PATH, map_location=device)
clean_state = {k.replace("model.", ""): v for k, v in state.items()}
model.load_state_dict(clean_state)
model.eval()
model.to(device)

# === TRANSPARENT OVERLAY  ===
cv2.namedWindow("TRANSPARENT_OVERLAY", cv2.WINDOW_NORMAL)
cv2.resizeWindow("TRANSPARENT_OVERLAY", W, H)
cv2.moveWindow("TRANSPARENT_OVERLAY", 0, 0)
cv2.setWindowProperty("TRANSPARENT_OVERLAY", cv2.WND_PROP_TOPMOST, 1)

hwnd = win32gui.FindWindow(None, "TRANSPARENT_OVERLAY")
exstyle = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE,
                       exstyle | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT)

# This line makes the black background invisible, red boxes stay
win32gui.SetLayeredWindowAttributes(hwnd, 0, 255, win32con.LWA_COLORKEY)

print("\n" + "="*80)
print("RED BOX OVERLAY IS LIVE — BOXES FLOAT OVER THE GAME")
print("Terminal confirms detection — Press Q to quit")
print("="*80 + "\n")

while True:
    img = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    small = cv2.resize(frame, (320, 320))

    tensor = torch.from_numpy(small / 255.0).permute(2, 0, 1).unsqueeze(0).float().to(device)

    with torch.no_grad():
        pred = model(tensor)[0]

    # Start with PURE BLACK image — this becomes transparent
    overlay = np.zeros((H, W, 3), np.uint8)

    found = 0
    for box, score, label in zip(pred["boxes"], pred["scores"], pred["labels"]):
        if score < CONF_THRESHOLD or int(label) != ENEMY_LABEL:
            continue

        found += 1
        x1, y1, x2, y2 = map(int, box.cpu().numpy())
        x1 = int(x1 * W / 320)
        y1 = int(y1 * H / 320)
        x2 = int(x2 * W / 320)
        y2 = int(y2 * H / 320)

        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 8)
        cv2.putText(overlay, f"HOSTILE {score:.2f}", (x1, y1-20),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 255), 4)

    if found > 0:
        print(f"→ {found} RED BOX(ES) ON ENEMIES @ {time.strftime('%H:%M:%S')}")

    cv2.imshow("TRANSPARENT_OVERLAY", overlay)
    if cv2.waitKey(1) == ord('q'):
        break

cv2.destroyAllWindows()
print("\nOverlay closed.")
