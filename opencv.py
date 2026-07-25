import cv2

face_cascade = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(r"haarcascade_eye.xml")



cap = None

try:
    if face_cascade.empty():
        raise Exception("Failed to load haarcascade_frontalface_default.xml")

    if eye_cascade.empty():
        raise Exception("Failed to load haarcascade_eye.xml")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise Exception("Unable to access the camera.")

    while True:
        ret,frame = cap.read()

        if not ret:
            raise Exception("Failed to read from the camera.")


        frame = cv2.flip(frame,1)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.1,5)
        for (x,y,w,h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,255,0),2)

            roi_gray = gray[y:y+h,x:x+w]
            roi_color = frame[y:y+h,x:x+w]

            eyes = eye_cascade.detectMultiScale(roi_gray,1.1,10)
            for (ex,ey,ew,eh) in eyes:
                cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(255,255,0),2)

        cv2.imshow("Camera",frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except Exception as e:
    print(f"Application Error,{e}")

finally:
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()







