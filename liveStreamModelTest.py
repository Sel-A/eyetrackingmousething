#imports
import cv2
import mediapipe as mp
import time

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
    for face in result.face_landmarks:
        #finds the center of rotation for the eye
        a = 1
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
faceLandmarker_configured = configModel("models/face_landmarker.task", handle_results)
cap: cv2.VideoCapture = cv2.VideoCapture(0,cv2.CAP_MSMF)

#stream loop
while True:
    #collecting info from the video stream
    stream:tuple[bool, cv2.typing.MatLike] =  cap.read()
    ret: bool = stream[0]
    f: cv2.typing.MatLike = stream [1]
    #if theres an image to see
    if ret:
        #converting color systems
        f_color: cv2.typing.MatLike = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        #finding facial results 
        frame: mp.Image = mp.Image(image_format=mp.ImageFormat.SRGB, data=f_color)
        faceLandmarker_configured.detect_async(frame, int((time.perf_counter())*1000))
        #echecking for/using results
        if latestResult is not None:
            drawResults(latestResult, f)

    #kills stream after pressing esc 
    if cv2.waitKey(1) & 0xFF == 27:  
        break
    #shows the stream + facial masks  
    cv2.imshow("camera stream", f)


#kills the cameras for reuse 
cap.release()
cv2.destroyAllWindows()

