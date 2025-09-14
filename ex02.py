import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تحويل إلى HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # تحديد مدى لون الجلد (تقريبي)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    # إنشاء قناع للون الجلد
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # العثور على الكونتور الأكبر (اليد غالبًا)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # حساب مركز اليد
        cx = x + w // 2

        if cx < frame.shape[1] // 3:
            direction = "Left"
        elif cx > 2 * frame.shape[1] // 3:
            direction = "Right"
        else:
            direction = "Center"

        cv2.putText(frame, f"Hand: {direction}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
