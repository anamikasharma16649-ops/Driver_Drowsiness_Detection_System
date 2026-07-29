import cv2
from datetime import datetime
import time


face_cascade = cv2.CascadeClassifier(r"haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(r"haarcascade_eye.xml")


cap = None

try:
    if face_cascade.empty():
        raise Exception("Failed to load haarcascade_frontalface_default.xml")

    if eye_cascade.empty():
        raise Exception("Failed to load haarcascade_eye.xml")

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    if not cap.isOpened():
        raise Exception("Unable to access the camera.")

    while True:
        ret,frame = cap.read()

        if not ret:
            raise Exception("Failed to read from the camera.")

        frame = cv2.flip(frame,1)
        date_time = datetime.now().strftime("%d/%m/%Y %I:%M:%S %p")
        cv2.putText(frame,date_time,(10,120),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,255),2)
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.1,5)
        face_count = len(faces)
        eye_count = 0
        if face_count > 0:
            cv2.putText(frame,f"Status: Face Detected",(10,30),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)
        else:
            cv2.putText(frame,f"Status: No Face",(10,30),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),2)
        cv2.putText(frame,f"faces: {face_count}",(10,60),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)
        for (x,y,w,h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)


            roi_gray = gray[y:y+h,x:x+w]
            roi_color = frame[y:y+h,x:x+w]

            eyes = eye_cascade.detectMultiScale(roi_gray,1.1,10)
            eye_count += len(eyes)
            for (ex,ey,ew,eh) in eyes:
                cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(255,0,0),2)
        cv2.putText(frame,f"eyes: {eye_count}",(10,90),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),2)
        cv2.imshow("Camera",frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            path = f"C:\\Users\\animi\\{filename}"

            cv2.imwrite(path, frame)
            print(f"Screenshot Saved: {filename}")
        elif key == ord("q"):
            break


except Exception as e:
    print(f"Application Error,{e}")

finally:
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()





