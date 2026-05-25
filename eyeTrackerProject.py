import cv2
import numpy as np
import time 
import mediapipe as mp


"""
intermediary between the subsystems for organization 
"""
class EyeTrackerSystem():
    def __init__(self):
        pass
class ComputerVisionSubsystem():
    #constructor
    def __init__(self, modelDir:str):
        #stream variables
        self.currStreamFrame:list[bool, cv2.typing.MatLike] = [False,None]
        self.streamCapturer: cv2.VideoCapture = cv2.VideoCapture(0,cv2.CAP_MSMF)
        #facial model variables
        self.modelDirectory = modelDir
        self.landmarkerModel = None
        self.configLiveStreamModel()
        self.modelResults:mp.tasks.vision.FaceLandmarkerResult = None
        
    ##visualization functions 
    #draws landmarks on the face
    def drawLandmarks(self):
        for face in self.modelResults.face_landmarks:
            for landmark in face:
                cv2.circle(
                    self.currStreamFrame[1], 
                    (
                        int(landmark.x*self.currStreamFrame[1].shape[1]),
                        int(landmark.y*self.currStreamFrame[1].shape[0])
                    ),
                    1, (255,0,255),-1
                )
    ##computer vision functions 
    """
    prereq for mediapipe livestream landmarker model, just stores the model results 
    should ONLY store results, attempting to do length tasks can cause freezes 
    """
    def resultPublisher(self, result: mp.tasks.vision.FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
        
        self.modelResults = result
    #configures the facial landmarker model
    def configLiveStreamModel(self,):
        #configuring the made model
        faceLandmarker_path = self.modelDirectory
        baseOptions = mp.tasks.BaseOptions 
        faceLandmarker = mp.tasks.vision.FaceLandmarker
        faceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        faceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
        visionRunningMode = mp.tasks.vision.RunningMode
        #limited to one face/user
        options = faceLandmarkerOptions(
            base_options=baseOptions(model_asset_path=faceLandmarker_path),
            running_mode=visionRunningMode.LIVE_STREAM,
            result_callback = self.resultPublisher,
            num_faces = 1
        )
        self.landmarkerModel = faceLandmarker.create_from_options(options)
        return self.landmarkerModel
    ##stream functions
    #runs the livestream
    def runCameraStream(self,proccessingFunc=None,visualizerFunc=None):
        while True:
            #captures the most recent stream frame
            temp = self.streamCapturer.read()
            self.currStreamFrame[0] = temp[0]
            self.currStreamFrame[1] = temp[1]
            #if there exists a frame 
            if (self.currStreamFrame[0]):
                #swap color systems and convert image data types to find faces
                self.landmarkerModel.detect_async(
                    mp.Image(
                        image_format=mp.ImageFormat.SRGB, 
                        data=cv2.cvtColor(
                            self.currStreamFrame[1], 
                            cv2.COLOR_BGR2RGB
                        )
                    ),
                    #gets the current time in ms/s and just makes it ms for logging
                    int(time.perf_counter()*1000)
                )
                #draws all the models findings
                if (self.modelResults!=None):
                    self.drawLandmarks()
                
            #kills stream after pressing esc 
            if cv2.waitKey(1) & 0xFF == 27:  
                break
            #shows the stream + facial masks  
            cv2.imshow("camera stream", self.currStreamFrame[1])

class VisionProcessingSubsystem():
    def __init__(self):
        #camera measurement variables
        self.resolution = {"w":0,"h":0}
        self.intrinsicFocalLengths = {"x":0,"y":0} 
        self.principlePoint = {
            "x":self.resolution["w"]/2,
            "y":self.resolution["h"]/2
        }
        #camera sensor skew assumed to be zero
        self.skew = 0
        self.intrinsicMatrix = np.array([
            [self.intrinsicFocalLengths["x"],self.skew,self.principlePoint["y"]],
            [0,self.intrinsicFocalLengths["y"],self.principlePoint["y"]],
            [0,0,1]
        ],dtype='float64')
        self.intrinsicMatrixInverse =np.linalg.inv(self.intrinsicMatrix)
        #eye variables
        self.landmarkIndexes = {
            "left_eye":{
                "contour":[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                "iris":[469, 470, 471, 472]
            },
            "right_eye":{
                "contour":[ 263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
                "iris":[474, 475, 476, 477]
            },
        }
        self.avgEyePupilPos = {
        "left_eye":
            {"contour":np.array([[0],[0],[1]], dtype='float64'),"iris":np.array([[0],[0],[1]], dtype='float64')},
        "right_eye":
            {"contour":np.array([[0],[0],[1]], dtype='float64'),"iris":np.array([[0],[0],[1]], dtype='float64')}
        }
    
    """
    finds the normalized picture centers of all eye and pupil landmarks for estimation
    please make this look better 
    """   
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
    def findExtrinsicMatrix():
        pass
    def determineAvgEyePupilPos(self, result: mp.tasks.vision.FaceLandmarkerResult):
        #finds the normalized points
        self.avgEyePupilPos = self.findNormalizedCenters(result,self.landmarkIndexes)    
        #converts to screen points and then world poitnts (wihtout z coord)
        for eye in self.landmarkIndexes:
            for feature in eye:
                self.avgEyePupilPos[eye][feature][0]*=self.resoultion["w"]
                self.avgEyePupilPos[eye][feature][1]*=self.resoultion["h"]
                self.avgEyePupilPos[eye][feature] = self.intrinsicMatrixInverse@self.avgEyePupilPos[eye][feature]


#test = ComputerVisionSubsystem("models/face_landmarker.task")
#test.runCameraStream()





