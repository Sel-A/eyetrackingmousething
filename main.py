###imports
##mediapipe
#model imports
import mediapipe as mp
from mediapipe.tasks import python 
from mediapipe.tasks.python import vision
#visualization imports
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
#cv2
import cv2
#numpy
import numpy as np


##functions
#checks an image directory via attempting to displaying it
def imageDirectoryCheck(imgDir):
    imgTemp = cv2.imread(imgDir)
    cv2.imshow(imgDir, imgTemp)
    cv2.waitKey(0)  

#configs and returns a model
def configFacialModel(taskDir):
    #landmarker task initialization/configuration
    baseOptions = mp.tasks.BaseOptions
    faceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    #configures the task for facial landmark detection for a single image
    options = FaceLandmarkerOptions(
        base_options=baseOptions(model_asset_path=taskDir),
        running_mode=VisionRunningMode.IMAGE
    )
    #returns facial landmark model
    return faceLandmarker.create_from_options(options)

##variables
#pathways
model_path_facialLandmark_directory = "models/face_landmarker.task"
sample_photo_directory = "sampleimages/danhentschel_bored.jpg"

#images
#converts to a 
image = cv2.imread(sample_photo_directory)
rgb_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
test_arr = np.zeros((800,800,3), np.uint8)
##setup

##model usage
with configFacialModel(model_path_facialLandmark_directory) as landmarker:
    landmark_results = landmarker.detect(rgb_frame)
    for face in landmark_results.face_landmarks:
        for lm in face:
            cv2.circle(test_arr, (int(lm.x*800), int(lm.y*800)), 2, (0,255,0), -1)
cv2.imshow("test",test_arr)
cv2.waitKey(0)