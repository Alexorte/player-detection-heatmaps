import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

LAMBDA_DIST = 0.015
MAX_JUMP = 120
MIN_AREA = 100
MIN_PROB = 0.5

def tracking_heatmap(model, video_path, target_team, end_frame, show_tracking=False, tracking_placeholder=None, grid_x=50, grid_y=34):

    heatmap = np.zeros((grid_y, grid_x), dtype=np.float32)
    cap = cv2.VideoCapture(video_path)
    prev_center = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= end_frame: break
        frame_idx += 1

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Elección de color según el equipo
        if target_team == "home":
            lower, upper = (100, 80, 50), (130, 255, 255)
            mask = cv2.inRange(hsv, lower, upper)
        else:
            lower1, upper1 = (0, 70, 50), (10, 255, 255)
            mask1 = cv2.inRange(hsv, lower1, upper1)
            lower2, upper2 = (170, 70, 50), (179, 255, 255)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)

        mask = cv2.medianBlur(mask, 5)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        batch_crops = []      # Guardamos los candidatos de este frame
        batch_coords = []     # Guardamos las coordenadas de los candidatos
        batch_bboxes = []

        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_AREA: continue

            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2

            # Recortamos para quedarnos solo con el candidato
            crop_size = 32
            half = crop_size // 2
            
            y1 = max(0, cy - half)
            y2 = min(frame.shape[0], cy + half)
            x1 = max(0, cx - half)
            x2 = min(frame.shape[1], cx + half)
            
            crop_raw = frame[y1:y2, x1:x2]
            
            # Si el recorte no es del tamaño esperado, lo rellenamos
            if crop_raw.shape[0] != crop_size or crop_raw.shape[1] != crop_size:
                crop = np.full((crop_size, crop_size, 3), (40, 140, 40), dtype=np.uint8)
                dst_h, dst_w = crop_raw.shape[:2]
                crop[0:dst_h, 0:dst_w] = crop_raw
            else:
                crop = crop_raw

            crop = crop.astype(np.float32) / 255.0

            batch_crops.append(crop)
            batch_coords.append((cx, cy))
            batch_bboxes.append((x,y,w,h))

        # Predicción
        best_score = -1e9
        best_center = None
        best_bbox = None
        best_prob_val = 0.0
        predictions = []

        if len(batch_crops) > 0:
            input_batch = np.array(batch_crops)
            
            predictions = model.predict(input_batch, verbose=0) 
            
            for i, prob_arr in enumerate(predictions):
                prob = float(prob_arr[0])
                cx, cy = batch_coords[i] 

                if prev_center is not None:
                    dist = np.linalg.norm(np.array([cx, cy]) - np.array(prev_center))
                    if dist > MAX_JUMP: continue
                    score = prob - LAMBDA_DIST * dist
                else:
                    score = prob

                if score > best_score:
                    best_score = score
                    best_center = (cx, cy)
                    best_prob_val = prob
                    best_bbox = batch_bboxes[i]

        # Actualización del heatmap
        if best_center is not None and best_prob_val > MIN_PROB:
            prev_center = best_center
            
            fx = best_center[0] / frame.shape[1]
            fy = best_center[1] / frame.shape[0]

            col = int(fx * grid_x)
            row = int((1 - fy) * grid_y)

            col = np.clip(col, 0, grid_x - 1)
            row = np.clip(row, 0, grid_y - 1)
            heatmap[row, col] += 1
        else:
            prev_center = None
        
        if show_tracking and tracking_placeholder is not None:
            vis = frame.copy()

            for i, prob in enumerate(predictions):
                prob = float(prob[0])
                if prob < 0.1: continue
                bx, by, bw, bh = batch_bboxes[i]
                cv2.rectangle(vis, (bx, by), (bx + bw, by+ bh), (0, 255, 255), 1)
                cv2.putText(vis, f"{prob:.2f}", (bx, max(0, by-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            if best_center is not None and best_prob_val > MIN_PROB:
                bx, by, bw, bh = best_bbox
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                cv2.putText(vis,f"TARGET {best_prob_val:.2f}", (bx, max(0,by-15)),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            tracking_placeholder.image(vis_rgb, channels="RGB", width=1500)

    cap.release()

    # Generación del heatmap
    heatmap = gaussian_filter(heatmap, sigma=1.8)
    if heatmap.max() > 0: heatmap /= heatmap.max()

    return heatmap