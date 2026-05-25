import pyautogui as mouse, sys
size = mouse.size()
while True: 
    mouse.moveTo(int(size[0]/2),int(size[1]/2)) 
