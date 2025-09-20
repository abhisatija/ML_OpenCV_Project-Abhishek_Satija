import cv2
import numpy as np
import Hand_Tracking_Module as htm
import time
import autopy

###################################
wCam, hCam = 640, 480
frameR = 100 # Frame Reduction
smoothening = 5
###################################

pTime = 0
plocX, plocY = 0, 0
clocX, clocY = 0, 0


cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
detector = htm.handDetector(max_num_hands=1)
wScreen, hScreen = autopy.screen.size()
# print(wScreen, hScreen)
# wScreen = 1366
# hScreen = 768



while True:
    # 1. Find the hand Landmarks
    success, img = cap.read()
    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)

    # 2. Get the tip of Index and Middle fingers
    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]
        x2, y2 = lmList[12][1:]
        # print(x1, y1, x2, y2)

        # 3. Check which finger is up.
        fingers = detector.fingersUp()
        # print(fingers)
        cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR), (255, 0, 255), 2)

        # 4. Only index finger in Moving mode
        if fingers[1] == 1 and fingers[2] == 0:

            # 5. Convert Co-ordinates
            x3 = np.interp(x1, (frameR, wCam-frameR), (0, wScreen))
            y3 = np.interp(y1, (frameR, hCam-frameR), (0, hScreen))

            # 6. Smoothen the values.
            clocX = plocX + (x3 - plocX) / smoothening
            clocY = plocY + (y3 - plocY) / smoothening

            # 7. Move the mouse
            autopy.mouse.move(wScreen - clocX, clocY)
            cv2.circle(img, (x1, y1), 10, (54, 235, 30), cv2.FILLED)
            plocX, plocY = clocX, clocY

        # 8. Both Index and Middle Fingers are Up: Clicking Mode
        if fingers[1] == 1 and fingers[2] == 1:
            # 9. Find the distance between finger.
            length, img, lineInfo = detector.findDistance(8, 12, img)
            print(length)
            # 10. Click mouse if distance is short
            if length < 40:
                cv2.circle(img, (lineInfo[4], lineInfo[5]),
                           10, (255, 235, 30), cv2.FILLED)
                autopy.mouse.click()




    # 11. Frame Rate
    cTime = time.time()
    fps = 1/(cTime - pTime)
    pTime = cTime
    cv2.putText(img, str(int(fps)), (15, 35), cv2.FONT_HERSHEY_PLAIN, 2,
                (255, 0, 0), 2)


    # 12. Display the Image
    cv2.imshow('Image', img)
    cv2.waitKey(1)

