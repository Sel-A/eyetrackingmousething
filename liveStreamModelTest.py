#imports
import cv2
import mediapipe as mp
import time
import numpy as np

#functions 
def handle_results(result: mp.tasks.vision.FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    #print('face landmarker result: {}'.format(result)) 
    #globally stores results in order to stop mediapipe from stalling itself
    global latestResult
    latestResult = result   
def configModel(directory:str, callbackFunc):
    #configuring model options/path
    faceLandmarker_path = directory
    baseOptions = mp.tasks.BaseOptions 
    faceLandmarker = mp.tasks.vision.FaceLandmarker
    faceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    faceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
    visionRunningMode = mp.tasks.vision.RunningMode
    #limited to one face/user
    options = faceLandmarkerOptions(
        base_options=baseOptions(model_asset_path=faceLandmarker_path),
        running_mode=visionRunningMode.LIVE_STREAM,
        result_callback = callbackFunc,
        num_faces = 1
    )

    return faceLandmarker.create_from_options(options)
def drawResults(result: mp.tasks.vision.FaceLandmarkerResult, f:cv2.typing.MatLike):
    for face in result.face_landmarks:
        #draw landmarks on each face
        for landmark in face:
            cv2.circle(
                f, (int(landmark.x*f.shape[1]),int(landmark.y*f.shape[0])),
                1, (255,0,255),-1
            )
def find3DGazeVector(result: mp.tasks.vision.FaceLandmarkerResult, indexes):
    pass
def findNormalizedCenters(result: mp.tasks.vision.FaceLandmarkerResult, indexes):
    avgs = {
        "left_eye":
            {"contour":np.array([[0],[0],[1]], dtype='float64'),"iris":np.array([[0],[0],[1]], dtype='float64')},
        "right_eye":
            {"contour":np.array([[0],[0],[1]], dtype='float64'),"iris":np.array([[0],[0],[1]], dtype='float64')}
    }
    for face in result.face_landmarks:
        #finds the center of rotation and iris for the both eyes
        for i in indexes["left_eye"]["contour"]:
            avgs["left_eye"]["contour"] += np.array(
                [[face[i].x],[face[i].y],[0]]
            )/len(indexes["left_eye"]["contour"])   
        
        for i in indexes["right_eye"]["contour"]:
            avgs["right_eye"]["contour"] += np.array(
                [[face[i].x],[face[i].y],[0]]
            )/len(indexes["right_eye"]["contour"])   

        for i in indexes["left_eye"]["iris"]:
            avgs["left_eye"]["iris"] += np.array(
                [[face[i].x],[face[i].y],[0]]
            )/len(indexes["left_eye"]["iris"])   
       
        for i in indexes["right_eye"]["iris"]:
            avgs["right_eye"]["iris"] += np.array(
                [[face[i].x],[face[i].y],[0]]
            )/len(indexes["right_eye"]["iris"])   
    #returns a dict of the results
    return avgs

#variables
latestResult = None
facialLandmarkIndexes = {#figure out how to type hint this later
    "left_eye":{
        "contour":[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        "iris":[469, 470, 471, 472]
    },
    "right_eye":{
        "contour":[ 263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
        "iris":[474, 475, 476, 477]
    },
}
#intrinsic matrix (find more precise focal lengths later)
focal_x, focal_y = 1980,1980
resolution_w, resolution_h = 1920,1080
skew = 0
principalpoint_x,principalpoint_y = resolution_w/2,resolution_h/2 #assumed zero skew
intrinsic_matrix = np.array(
[
    [1/focal_x,-skew/(focal_x*focal_y),(skew*principalpoint_y-principalpoint_x*focal_y)/(focal_y*focal_x)],
    [0,1/focal_y,-principalpoint_y/focal_y],
    [0,0,1]
],dtype="float64")

faceLandmarker_configured = configModel("models/face_landmarker.task", handle_results)
cap: cv2.VideoCapture = cv2.VideoCapture(0,cv2.CAP_MSMF)

#stream loop
while True:
    #collecting info from the video stream
    stream:tuple[bool, cv2.typing.MatLike] = cap.read()
    ret: bool = stream[0]
    f: cv2.typing.MatLike = stream[1]
    #if theres an image to see
    if ret:
        #converting color systems
        f_color: cv2.typing.MatLike = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        #finding facial results 
        frame: mp.Image = mp.Image(image_format=mp.ImageFormat.SRGB, data=f_color)
        faceLandmarker_configured.detect_async(frame, int((time.perf_counter())*1000))
        #echecking for/using results
        if latestResult is not None:
            find3DGazeVector(latestResult, facialLandmarkIndexes)
            drawResults(latestResult, f)

    #kills stream after pressing esc 
    if cv2.waitKey(1) & 0xFF == 27:  
        break
    #shows the stream + facial masks  
    cv2.imshow("camera stream", f)


#kills the cameras for reuse 
cap.release()
cv2.destroyAllWindows()

