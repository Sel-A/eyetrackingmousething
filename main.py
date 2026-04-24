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
def generateImageNumpyArray(imgDir):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.imread(imgDir)).numpy_view().copy()
##setup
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
sample_photo_directory = "sampleimages/danhentschel_boingboing.jpg"

#images
image = cv2.imread(sample_photo_directory)
rgb_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
#we need an editable numpy array to actually draw the facial landmarks to visually see 
rgb_frame_nparray_copy = rgb_frame.numpy_view().copy()

##setup

##model usage
h = rgb_frame_nparray_copy.shape[0]
w= rgb_frame_nparray_copy.shape[1]
with configFacialModel(model_path_facialLandmark_directory) as landmarker:
    landmark_results = landmarker.detect(rgb_frame)
    for face in landmark_results.face_landmarks:
        for lm in face:
            cv2.circle(
                rgb_frame_nparray_copy, 
                (
                        int(lm.x*(w)), 
                        int(lm.y*(h))
                ), 
                1, 
                (0,0,255), 
                -1
            )
cv2.imshow("test",rgb_frame_nparray_copy)
cv2.waitKey(0)