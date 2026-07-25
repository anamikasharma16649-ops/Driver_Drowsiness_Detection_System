import cv2


cap = None

try:
        
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise Exception("Unable to access the camera.")

    while True:
        ret,frame = cap.read()

        if not ret:
            raise Exception("Failed to read frame from Camera.")


        frame = cv2.flip(frame,1)
        cv2.imshow("window",frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except Exception as e:
    print(f"Application Error, {e}")

finally:
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()