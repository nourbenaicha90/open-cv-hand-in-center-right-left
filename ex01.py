import cv2

# تحميل مصنف كشف الوجوه (Haar Cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# فتح الكاميرا
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تحويل الإطار إلى رمادي (أسرع للكشف)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # كشف الوجوه
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,  # لتقليل حجم الصورة كل مرة
        minNeighbors=5,   # عدد المربعات المجاورة للكشف
        minSize=(30, 30)  # أصغر حجم وجه ممكن
    )

    # رسم مربعات على الوجوه المكتشفة
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 0), 2)

    # عرض الإطار
    cv2.imshow("Webcam - Face Detection", frame)

    # اضغط على 1 للخروج
    if cv2.waitKey(1) & 0xFF == ord('1'):
        break

cap.release()
cv2.destroyAllWindows()
