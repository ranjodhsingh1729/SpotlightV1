import cv2

cap = cv2.VideoCapture(4)
if not cap.isOpened():
    raise RuntimeError("Cannot Open Camera!!!")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
