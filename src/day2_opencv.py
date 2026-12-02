import cv2

print("OpenCV is working!")

print("Version:", cv2.__version__)


import cv2

# Step 1: Read the F1 image
img = cv2.imread("images/f1.jpg")

# Step 2: Check whether image loaded
if img is None:
    print("Image not found!")
else:
    print("F1 image loaded successfully!")

    # Step 3: Display image information
    print("Image dimensions:", img.shape)

    # Step 4: Display the image
    cv2.imshow("F1 Racing Image", img)

    # Wait until a key is pressed
    cv2.waitKey(0)

    # Close image window
    cv2.destroyAllWindows()

import cv2

# Step 1: Load F1 image
img = cv2.imread("images/f1.jpg")

if img is None:
    print("Image not found!")

else:
    print("Original image loaded!")

    # Step 2: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 3: Display both images
    cv2.imshow("Original F1 Image", img)
    cv2.imshow("Grayscale F1 Image", gray)

    # Step 4: Print dimensions
    print("Original shape:", img.shape)
    print("Grayscale shape:", gray.shape)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


import cv2
import numpy as np

# Load F1 image
img = cv2.imread("images/f1.jpg")

if img is None:
    print("Image not found!")

else:
    # Convert BGR into HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Yellow color range
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([40, 255, 255])

    # Create yellow color mask
    yellow_mask = cv2.inRange(
        hsv,
        lower_yellow,
        upper_yellow
    )

    # Display results
    cv2.imshow("Original F1 Image", img)
    cv2.imshow("Yellow Detection",yellow_mask)

    print("HSV conversion successful!")
    print("Original shape:", img.shape)
    print("HSV shape:", hsv.shape)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


contours, hierarchy = cv2.findContours(
    yellow_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Number of yellow regions:", len(contours))

# Copy original image
result = img.copy()

# Draw contours
cv2.drawContours(
    result,
    contours,
    -1,
    (0, 255, 0),
    2
)

# Display result
cv2.imshow("Yellow Regions", result)

cv2.waitKey(0)
cv2.destroyAllWindows()


