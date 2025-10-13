"""
    Project Name:       ARJewelBox
    Date of Creation:   21 Jul 2020
    Purpose:            Demonstration of AR filters using python
    Description:
        AR Jewel Box is a virtual jewellery trial application where a person can
        trial a new jewellery with out physically handling it. This program
        showcase how AI can be used to implement AR. And how AR can be
        implemented using python.

    Version:
        V 0.0.1: Released with beta version
"""

################################   Libraries   ################################

import ctypes
import os.path
import uuid

import cv2
import loader
import numpy as np
import mediapipe as mp # <--- ADDED MEDIAPIPE

#############################   Global variables   ############################

# Uncomment the source you want to select;
# for file & rtsp don't forget to change the path in assets\configs\settings.json
VID_SOURCE = "USB_CAM"
# VID_SOURCE = "FILE"
# VID_SOURCE = "RTSP"

# Change to True if you need to flip image
NEED_FLIP = True 

# Default width & height of the images
WIDTH = 720
HEIGHT = 640

# Store the current jewellery information
jewellery = None
impose = None
mx = my = None
dw = dh = None

# Global variable to hold MediaPipe solutions
MP_SOLUTIONS = None 


#############################   Helper functions   ############################

def draw_guidance_text(frame, text):
    """
    Draws instructional text on the frame.
    """
    # Use BGR color (white text with red background box)
    font = cv2.FONT_HERSHEY_COMPLEX_SMALL
    font_scale = 1
    font_thickness = 1
    text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
    
    # Position text near the bottom center
    text_x = int((WIDTH - text_size[0]) / 2)
    text_y = HEIGHT - 30
    
    # Draw a semi-transparent background rectangle (Red color)
    overlay = frame.copy()
    cv2.rectangle(overlay, (text_x - 10, text_y - text_size[1] - 5), (text_x + text_size[0] + 10, text_y + 5), (0, 0, 255), -1)
    
    # Blend the rectangle with the frame (alpha blending)
    alpha = 0.4
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_BGRA2BGR)
    frame_bgr = cv2.addWeighted(overlay_bgr, alpha, frame_bgr, 1 - alpha, 0)
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA)
    
    # Redraw text on the newly blended frame
    cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255, 255, 255, 255), font_thickness, cv2.LINE_AA)
    
    return frame


def update_impose():
    """
    Update the new jewellery info when previous or next button is pressed.

    Returns:
        None
    """
    global impose, mx, my, dw, dh
    impose = jewellery["path"]
    mx, my = jewellery["x"], jewellery["y"]
    dw, dh = jewellery["dw"], jewellery["dh"]


def save_picture(curr_frame):
    """
    Save the current frame as JPEG image.

    Args:
        curr_frame (np.array): Current frame when user wanted to save it
    Returns:
        None
    """
    # Create the output folder if not exists
    if not os.path.exists(loader.get_absolute_path("captures", True)):
        os.makedirs(loader.get_absolute_path("captures", True))

    filename = r"captures\Capture_"+str(uuid.uuid4())[:6]+".jpg"
    filename = loader.get_absolute_path(filename, True)
    # Get a unique filename
    while os.path.exists(filename):
        filename = r"captures\Capture_" + str(uuid.uuid4())[:6]+".jpg"
        filename = loader.get_absolute_path(filename, True)
    cv2.imwrite(filename, curr_frame)


# --- NEW HELPER: Get Landmark Point ---
def get_point(landmark, frame_w, frame_h):
    return (int(landmark.x * frame_w), int(landmark.y * frame_h))

###############################   Main Program   ##############################

if __name__ == "__main__":
    
    # Set window icon during .exe execution
    MY_APP_ID = "asutosh.arjbx.v0.0.1"  # arbitrary string
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(MY_APP_ID)

    # Get the source from settings configuration file
    cam = cv2.VideoCapture(loader.get_source(VID_SOURCE))
    cv2.imshow("preview", loader.generate_loading_screen(HEIGHT, WIDTH))

    # Load MediaPipe solutions and jewellery data
    mp_solutions, jewelleries = loader.load_files()
    FACE_MESH, HANDS = mp_solutions
    jewel_key_list = list(jewelleries)
    
    # Set the first jewellery as current jewellery in use
    curr_jewel_index = 0
    jewellery = jewelleries[jewel_key_list[curr_jewel_index]]
    impose = jewellery["path"]
    mx, my = jewellery["x"], jewellery["y"]
    dw, dh = jewellery["dw"], jewellery["dh"]
    
    # Start reading the frames from source
    check, frame = cam.read()
    cv2.waitKey(2000)
    
    # Define Landmarks for Jewelry Anchors (Example indices)
    # FaceMesh Landmarks: 152 (Lower Lip/Neck), 132 (Right Ear Lobe), 361 (Left Ear Lobe)
    # Hands Landmarks: 0 (Wrist), 12 (Middle Finger Tip), 15 (Ring Finger MCP)
    FACE_NECK_LANDMARK = 152 
    FACE_R_EAR_LANDMARK = 132
    FACE_L_EAR_LANDMARK = 361
    HAND_WRIST_LANDMARK = 0
    HAND_RING_FINGER_BASE_LANDMARK = 14 # Base of the ring finger

    if check:
        # If able to read the source; start capturing frames
        while check:
            check, frame = cam.read()
            if not check:
                continue

            if NEED_FLIP:
                frame = cv2.flip(frame, 1)

            frame = cv2.resize(frame, (WIDTH, HEIGHT))
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # MediaPipe needs RGB
            frame_bgr_with_alpha = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA) # Output Frame
            
            # --- MEDIAPIPE PROCESSING ---
            
            jewel_type = jewellery.get("type", "necklace") 
            guidance_text = "Ready to try on a piece!"
            
            detection_successful = False
            anchor_points = []
            
            # --- FACE AND NECK DETECTION ---
            if jewel_type in ["necklace", "earring"]:
                results_face = FACE_MESH.process(frame_rgb)
                if results_face.multi_face_landmarks:
                    face_landmarks = results_face.multi_face_landmarks[0].landmark
                    detection_successful = True
                    
                    if jewel_type == "necklace":
                        # Anchor on the neck/chin area
                        anchor_points.append(get_point(face_landmarks[FACE_NECK_LANDMARK], WIDTH, HEIGHT))
                        guidance_text = "Necklace Ready!"
                        
                    elif jewel_type == "earring":
                        # Anchor on both ears
                        anchor_points.append(get_point(face_landmarks[FACE_R_EAR_LANDMARK], WIDTH, HEIGHT))
                        anchor_points.append(get_point(face_landmarks[FACE_L_EAR_LANDMARK], WIDTH, HEIGHT))
                        guidance_text = "Earrings Active!"
                    
                else:
                    guidance_text = "Please face the camera."
                    
            # --- HAND AND FINGER DETECTION ---
            elif jewel_type in ["bracelet", "ring"]:
                results_hands = HANDS.process(frame_rgb)
                if results_hands.multi_hand_landmarks:
                    detection_successful = True
                    
                    for hand_landmarks in results_hands.multi_hand_landmarks:
                        
                        if jewel_type == "bracelet":
                            # Anchor on the wrist (Landmark 0)
                            anchor_points.append(get_point(hand_landmarks.landmark[HAND_WRIST_LANDMARK], WIDTH, HEIGHT))
                            guidance_text = "Bracelet Ready!"
                            
                        elif jewel_type == "ring":
                            # Anchor on the base of the ring finger (Landmark 13)
                            anchor_points.append(get_point(hand_landmarks.landmark[HAND_RING_FINGER_BASE_LANDMARK], WIDTH, HEIGHT))
                            guidance_text = "Ring Ready!"
                        
                if not detection_successful:
                    if jewel_type == "bracelet":
                        guidance_text = "Show your wrist/hand clearly for the bracelet."
                    elif jewel_type == "ring":
                        guidance_text = "Hold your finger steady for the ring."


            # 3. DRAWING LOGIC (Applied to all anchor points)
            if anchor_points:
                
                for anchor_x, anchor_y in anchor_points:
                    
                    # --- Image Sizing ---
                    img_h, img_w, _ = impose.shape
                    
                    # Base size logic remains here, but we simplify the variable names
                    if jewel_type == "earring":
                        target_w, target_h = int(WIDTH * 0.1 * dw), int(WIDTH * 0.1 * dh)
                    elif jewel_type == "ring":
                        target_w, target_h = int(WIDTH * 0.05 * dw), int(WIDTH * 0.05 * dh)
                    else:
                        base_size = int(WIDTH * dw)
                        target_w, target_h = base_size, int(base_size * dh)
                        
                    new_impose = cv2.resize(impose, (target_w, target_h))
                    ih, iw, c = new_impose.shape # Note: ih and iw are now the resized dimensions
                    
                    # --- Determine Drawing Position (Anchor + Offset) ---
                    draw_x = anchor_x - int(iw / 2) + mx
                    draw_y = anchor_y - int(ih / 2) + my
                    
                    if jewel_type == "necklace":
                        draw_y = anchor_y + 10 
                    
                    # --- NUMPY SLICING (Revised Logic) ---
                    
                    # 1. Define the crop area (intersection) on the main frame (y1_frame:y2_frame)
                    y1_frame = max(0, draw_y)
                    y2_frame = min(HEIGHT, draw_y + ih)
                    x1_frame = max(0, draw_x)
                    x2_frame = min(WIDTH, draw_x + iw)
                    
                    # 2. Define the corresponding slice on the smaller imposed image (y1_impose:y2_impose)
                    # We only slice the part of the imposed image that actually makes it onto the frame
                    y1_impose = y1_frame - draw_y
                    y2_impose = ih - (draw_y + ih - y2_frame)
                    x1_impose = x1_frame - draw_x
                    x2_impose = iw - (draw_x + iw - x2_frame)
                    
                    # *** CRITICAL CHECK ***: Ensure slices are non-zero before trying to blend
                    if (y2_frame - y1_frame > 0) and (x2_frame - x1_frame > 0):
                        
                        # 3. Get the alpha mask
                        alpha_s = new_impose[y1_impose:y2_impose, x1_impose:x2_impose, 3] / 255.0
                        alpha_l = 1.0 - alpha_s
                        
                        # 4. Perform the blend on the RGB channels (Now guaranteed to match size)
                        for c_idx in range(0, 3):
                            frame_bgr_with_alpha[y1_frame:y2_frame, x1_frame:x2_frame, c_idx] = (
                                alpha_s * new_impose[y1_impose:y2_impose, x1_impose:x2_impose, c_idx] +
                                alpha_l * frame_bgr_with_alpha[y1_frame:y2_frame, x1_frame:x2_frame, c_idx]
                            )

            # 4. Draw guidance text if detection failed
            if not detection_successful and jewel_type in ["necklace", "earring", "bracelet", "ring"]:
                frame_bgr_with_alpha = draw_guidance_text(frame_bgr_with_alpha, guidance_text)

            # Display the final image
            cv2.imshow("preview", frame_bgr_with_alpha)

            # Set ESC key to quit the program
            k = cv2.waitKey(15)
            if k == 27:
                break

            # Goto next jewellery when N is pressed (Unchanged logic)
            elif k == ord("n") or k == ord("N"):
                if curr_jewel_index + 1 != len(jewel_key_list):
                    curr_jewel_index += 1
                else:
                    curr_jewel_index = 0
                jewellery = jewelleries[jewel_key_list[curr_jewel_index]]
                update_impose()

            # Goto previous jewellery when P is pressed (Unchanged logic)
            elif k == ord("p") or k == ord("P"):
                if curr_jewel_index - 1 < 0:
                    curr_jewel_index = len(jewel_key_list) - 1
                else:
                    curr_jewel_index -= 1
                jewellery = jewelleries[jewel_key_list[curr_jewel_index]]
                update_impose()

            # Save the picture when S is pressed (Unchanged logic)
            elif k == ord("s") or k == ord("S"):
                save_picture(frame)

    else:
        print("Error: Can't read camera")

    cv2.destroyAllWindows()
    cam.release()