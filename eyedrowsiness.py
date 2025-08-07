from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import cv2
import winsound

frequency = 2500
duration = 1000

def EyeAspectRatio(eye):
    A = dist.euclidean(eye[1],eye[5])
    B = dist.euclidean(eye[2],eye[4])
    
    C = dist.euclidean(eye[0],eye[3])
    
    ear = (A+B)/(2.0*C)
    return ear

count = 0
earThresh = 0.3
earFrame = 48

shapePredictor = "shape_predictor_68_face_landmarks.dat"

cam = cv2.VideoCapture(0)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(shapePredictor)

(Lst,Len) = face_utils.FACIAL_LANDMARKS_IDXS['left_eye']
(Rst,Ren) = face_utils.FACIAL_LANDMARKS_IDXS['right_eye']

while True :
    _,frame = cam.read()
    frame = imutils.resize(frame,width=500)
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    rects = detector(gray,0)
    i = 1
    for rect in rects:
        print("------------------------------------------")
        print("Rect",i)
        shape = predictor(gray,rect)
        print("Shape :",shape)
        shape = face_utils.shape_to_np(shape=shape)
        
        leftEye = shape[Lst:Len]
        rightEye = shape[Rst:Ren]
        
        leftEar = EyeAspectRatio(leftEye)
        rightEar = EyeAspectRatio(rightEye)
        
        ear = (leftEar + rightEar) / 2.0
        
        leftHull = cv2.convexHull(leftEye)
        rightHull = cv2.convexHull(rightEye)
        
        cv2.drawContours(frame,[leftHull],-1,(0,0,255),1)
        cv2.drawContours(frame,[rightHull],-1,(0,0,255),1)
        
        if ear < earThresh :
            count += 1
            print(count)
            if count >= earFrame :
                cv2.putText(frame,"Drowciness detected!!!",(12,20),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),1)
                winsound.Beep(frequency=frequency,duration=duration)
            
        else :
            count = 0
                
    cv2.imshow("Frame",frame)
    key = cv2.waitKey(1)
    if key == 27 :
        break
cam.release()
cv2.destroyAllWindows()
                       