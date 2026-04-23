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
#draws the facial model's findings onto its image
def draw_landmarks_on_image(rgb_image, detection_result):
  face_landmarks_list = detection_result.face_landmarks
  annotated_image = np.copy(rgb_image)
  # Loop through the detected faces to visualize.
  for idx in range(len(face_landmarks_list)):
    face_landmarks = face_landmarks_list[idx]
    # Draw the face landmarks.
    drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style())
    drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
        landmark_drawing_spec=None,
        connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style())
    drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
          landmark_drawing_spec=None,
          connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style())
    drawing_utils.draw_landmarks(
        image=annotated_image,
        landmark_list=face_landmarks,
        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
          landmark_drawing_spec=None,
          connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style())

  return annotated_image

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
sample_photo_directory = "sampleimages/man_stare.jpg"

#images
#converts to a 
image = cv2.imread(sample_photo_directory)
rgb_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
##setup

##model usage
with configFacialModel(model_path_facialLandmark_directory) as landmarker:
    landmark_results = landmarker.detect(rgb_frame)
    print(landmark_results)
    image_withmarkings = draw_landmarks_on_image(rgb_frame,landmark_results)
    cv2.imshow(cv2.cvtColor(image_withmarkings, cv2.RGB2BGR))

