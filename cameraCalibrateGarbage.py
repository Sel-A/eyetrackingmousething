import cv2
import numpy as np
import glob

# ======================================
# CHECKERBOARD SETTINGS
# ======================================
CHECKERBOARD = (8, 6)
SQUARE_SIZE = 1.0

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

# ======================================
# PREPARE OBJECT POINTS
# ======================================
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2)

objp *= SQUARE_SIZE

objpoints = []
imgpoints = []

# ======================================
# LOAD IMAGES
# ======================================
images = glob.glob("calibrationimages/*.jpg")

if len(images) == 0:
    print("No calibration images found.")
    exit()

for fname in images:

    img = cv2.imread(fname)

    if img is None:
        print(f"Failed to load: {fname}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ret, corners = cv2.findChessboardCorners(
        gray,
        CHECKERBOARD,
        None
    )

    if ret:

        objpoints.append(objp)

        corners2 = cv2.cornerSubPix(
            gray,
            corners,
            (11,11),
            (-1,-1),
            criteria
        )

        imgpoints.append(corners2)

        cv2.drawChessboardCorners(
            img,
            CHECKERBOARD,
            corners2,
            ret
        )

        cv2.imshow("Calibration", img)
        cv2.waitKey(150)

        print(f"[SUCCESS] Corners found in: {fname}")

    else:
        print(f"[FAILED] No corners found in: {fname}")

cv2.destroyAllWindows()

# ======================================
# CALIBRATION
# ======================================
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)

# ======================================
# PRINT RESULTS
# ======================================
print("\n==============================")
print("CALIBRATION RESULTS")
print("==============================\n")

print("RMS Reprojection Error:")
print(ret)

print("\nCamera Matrix:")
print(camera_matrix)

print("\nFocal Lengths:")
print(f"fx = {camera_matrix[0,0]}")
print(f"fy = {camera_matrix[1,1]}")

print("\nPrincipal Point:")
print(f"cx = {camera_matrix[0,2]}")
print(f"cy = {camera_matrix[1,2]}")

print("\nDistortion Coefficients:")
print(dist_coeffs.ravel())

# ======================================
# MEAN REPROJECTION ERROR
# ======================================
total_error = 0

for i in range(len(objpoints)):

    imgpoints2, _ = cv2.projectPoints(
        objpoints[i],
        rvecs[i],
        tvecs[i],
        camera_matrix,
        dist_coeffs
    )

    error = cv2.norm(
        imgpoints[i],
        imgpoints2,
        cv2.NORM_L2
    ) / len(imgpoints2)

    total_error += error

mean_error = total_error / len(objpoints)

print("\nMean Reprojection Error:")
print(mean_error)

# ======================================
# SAVE PARAMETERS
# ======================================
np.save("camera_matrix.npy", camera_matrix)
np.save("dist_coeffs.npy", dist_coeffs)

print("\nCalibration data saved.")