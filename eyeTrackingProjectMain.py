import cv2
import numpy as np
import time 
import mediapipe as mp
import pyautogui as mouse, sys
import math
import typing
from typing import List

class EyeTrackerSystem():
    #constructor
    def __init__(self, modelDir:str):
        #mouse variables
        self.mousePos = [0,0]
        #stream variables
        self.currStreamFrame:list[bool, cv2.typing.MatLike] = [False,None]
        self.streamCapturer: cv2.VideoCapture = cv2.VideoCapture(0,cv2.CAP_MSMF)
        #facial model variables
        self.modelDirectory = modelDir
        self.landmarkerModel = None
        self.configLiveStreamModel()
        self.modelResults:mp.tasks.vision.FaceLandmarkerResult = None
        #intrinsic characteristics of the camera
        self.screenRes = [1920,1080] #w,h
        self.focalLengths = [982.2304621681628, 986.3335090756913]
        self.principalPoint = [633.3640957379915, 428.11874799918115]
        self.distortionCoeffs = np.array([-0.16114513, 1.03892366, 0.00308436, -0.00681963, -1.76628202],dtype='float64')
        #extrinsic matrix (nose rel to cam rel)
        self.extrinsicMatrix = None  
        #eye variables
        self.eyeAspectCamRelCenters = {}
        self.leftEyeContourLmIndexes = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
        self.leftEyeIrisLmIndexes = [469, 470, 471, 472]
        self.rightEyeContourLmIndexes = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
        self.rightEyeIrisLmIndexes = [474, 475, 476, 477]
        self.keyEyeIndexes = {
            "leftEyeContour":self.leftEyeContourLmIndexes,
            "leftEyeIris":self.leftEyeIrisLmIndexes,
            "rightEyeContour":self.rightEyeContourLmIndexes,
            "rightEyeIris":self.rightEyeIrisLmIndexes
        }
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
    #prereq for mediapipe livestream landmarker model, just stores the model results 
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
    #runs the livestream
    def runCameraStream(self):
        while True:
            #captures the most recent stream frame
            temp = self.streamCapturer.read()
            self.currStreamFrame[0] = temp[0]
            self.currStreamFrame[1] = temp[1]
            #captures the frame size
            h,w = self.currStreamFrame[1].shape[:2]
            self.screenRes = [w,h]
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
                    if len(self.modelResults.face_landmarks)!=0:
                        self.drawLandmarks()
                        if (self.determineExtrinsicMatrix()):
                            self.determineIntersection()
                            print(self.mousePos)
            #kills stream after pressing esc 
            if cv2.waitKey(1) & 0xFF == 27:  
                break
            #shows the stream + facial masks  
            cv2.imshow("camera stream", self.currStreamFrame[1])
    #normalizes the vector (divides itself by its magnitude)
    def normalize(self, vector:np.ndarray):
        magnitude = 0
        vec = vector.flatten()
        for component in vec: 
            magnitude += component*component
        magnitude = math.sqrt(magnitude)
        return vector*(1/magnitude)
    #determines the gaze vector
    def determineNormalGazeVector(self, eyePos2d:np.ndarray, pupilPos2d:np.ndarray, length3d:float, length2d:float, focalDists:List[float], normalizeFunc):
        heightRatio = length3d/length2d
        eye = eyePos2d.flatten()
        iris = pupilPos2d.flatten()
        gaze = np.array([	
            (eye[0]-iris[0])*heightRatio,
            (eye[1]-iris[1])*heightRatio*(focalDists[0]/focalDists[1]),
            focalDists[0]*heightRatio],
            dtype='float64'
        )
        return normalizeFunc(gaze)
    #finds the average 2d position of a set of landmarks
    def findPosAverage(self, modelResults, faceIndex, lmIndices, screenWidth, screenHeight):
        ans = np.array([[0],[0]], dtype='float64')
        faceLm = modelResults.face_landmarks
        if len(faceLm) != 0:
            for i in lmIndices:
                ans[0][0] += faceLm[i].x
                ans[1][0] += faceLm[i].y
            ans[0][0] *= screenWidth
            ans[1][0]*= screenHeight
            ans = ans * (1/len(faceLm))
        return ans
    #determines if the user is looking at the screen and where 
    def determineIntersection(self):
        #3d intercantahl distance (space between your eyes)
        ICD3d = 63 #mm, on average
        #determining 2d intercanthal distance
        leftCanthus = self.ModelResults.face_landmarks[133]
        rightCanthus = self.ModelResults.face_landmarks[362]
        canthus_deltax = (rightCanthus.x-leftCanthus.x)*self.screenRes[0]
        canthus_deltay = (rightCanthus.y-leftCanthus.y)*self.screenRes[1]
        ICD2d = math.sqrt(canthus_deltay*canthus_deltay + canthus_deltax*canthus_deltax )

        #determining the left eye's gaze vector
        leftIris = self.findPosAverage(self.modelResults,0,self.keyEyeIndexes["leftEyeIris"],self.screenRes[0],self.screenRes[1])
        leftContour = self.findPosAverage(self.modelResults,0,self.keyEyeIndexes["leftEyeContour"],self.screenRes[0],self.screenRes[1])
        leftGaze = self.determineNormalGazeVector(leftContour, leftIris, ICD3d, ICD2d,self.focalLengths)
        leftEyeOffset = np.linalg.inv(self.extrinsicMatrix) @ np.array([-30.25,28.125,7.135,1])

        """temp, only using the left eye for ease
        #the right eyes gaze vector
        rightIris = self.findPosAverage(self.modelResults,0,self.keyEyeIndexes["rightEyeIris"],self.screenRes[0],self.screenRes[1])
        rightContour = self.findPosAverage(self.modelResults,0,self.keyEyeIndexes["rightEyeContour"],self.screenRes[0],self.screenRes[1])
        rightGaze = self.determineNormalGazeVector(rightContour, rightIris, ICD3d, ICD2d,self.focalLengths)
        """
        #actually finds the point of gaze screen interception
        t_val = -leftEyeOffset[2]/leftGaze[2],
        self.mousePos[0], self.mousePos[1] = leftEyeOffset[0]+t_val*leftGaze[0],leftEyeOffset[1]+t_val*leftGaze[1]
    #determines the extrinsic matrix for the tranformation between nose and camera relative coord systems
    def determineExtrinsicMatrix(self):
        lm = self.modelResults.face_landmarks[0]
        #average face measurements
        nosePro = (14+27)/2
        icd = (28+35)/2
        nasalLength = (45+60)/2
        nasalHeight = (45+55)/2
        alarHeight = (13+12)/2
        eyeWidth = (28+30)/2
        success, rvec, tvec = cv2.solvePnP(
            np.array(
                [
                [0,0,0],#tip of your nose
                [0,nasalHeight-alarHeight,nosePro],#radix
                [0,(nasalHeight-alarHeight)/2,nosePro/2],#nasal bridge (estimated as tip radix midpoint)
                [(icd/2),(3/4)*(nasalHeight-alarHeight),nosePro],#right medial canthus
                [(icd/2)+eyeWidth,(3/4)*(nasalHeight-alarHeight),nosePro],#right lateral canthus
                [-(icd/2),(3/4)*(nasalHeight-alarHeight),nosePro],#left medial canthus
                [-(icd/2)-eyeWidth,(3/4)*(nasalHeight-alarHeight),nosePro],#left lateral canthus
                ],  
                dtype='float64'    
            ),
            np.array(
                [[self.screenRes[0]*lm[1].x,self.screenRes[1]*lm[1].y],
                [self.screenRes[0]*lm[168].x,self.screenRes[1]*lm[168].y],
                [self.screenRes[0]*lm[197].x,self.screenRes[1]*lm[197].y],
                [self.screenRes[0]*lm[362].x,self.screenRes[1]*lm[362].y],
                [self.screenRes[0]*lm[263].x,self.screenRes[1]*lm[263].y],
                [self.screenRes[0]*lm[133].x,self.screenRes[1]*lm[133].y],
                [self.screenRes[0]*lm[33].x,self.screenRes[1]*lm[33].y]],  
                dtype='float64'    
            ),
            np.array(
                [[self.focalLengths[0], 0,self.principalPoint[0]],
                [0,self.focalLengths[1],self.principalPoint[1]],
                [0,0,1]],
                dtype='float64'
            ),
            distCoeffs=self.distortionCoeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if success:
            t=tvec 
            r,_=cv2.Rodrigues(rvec)
            self.extrinsicMatrix = np.array(
                [
                    [r[0][0],r[0][1],r[0][2],t[0]],
                    [r[1][0],r[1][1],r[1][2],t[1]],
                    [r[2][0],r[2][1],r[2][2],t[2]]                ],
                dtype='float64'

            )      
        return success 




eyeTracker = EyeTrackerSystem("models/face_landmarker.task")
eyeTracker.runCameraStream()

