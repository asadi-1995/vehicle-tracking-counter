import ultralytics
from ultralytics import YOLO
import csv
import cv2
import os

model = YOLO("yolov8n.pt") 
results = model.track(source="video_crop.mp4",tracker = "bytetrack.yaml",classes = [2,3,7],conf = 0.3 , imgsz = 1280 , show=False , stream=True )
seen = {}
from collections import Counter
det_classes = Counter()
rx1,ry1,rx2,ry2 = 0 , 0 , 610 , 600

line_y = 150
prev_cy = {}
crossed = set()
count_up = {"car":0 , "motorcycle":0}
count_down = {"car":0 , "motorcycle":0}

fps = cv2.VideoCapture("video_crop.mp4").get(cv2.CAP_PROP_FPS)
frame_no = 0

for r in results:
    frame_no += 1
    now = frame_no / fps
    if r.boxes.id is not None:
        
        ids = (r.boxes.id.int().tolist())
        classes_list = (r.boxes.cls.int().tolist())
        for car_id,box,c in zip(ids , r.boxes.xyxy.tolist() , classes_list):
            x1,y1,x2,y2 = box
            det_classes[model.names[c]] +=1
            cx = (x1+x2) / 2
            cy = (y1+y2) / 2
            
            if not (rx1 < cx < rx2 and ry1 < cy < ry2):
                continue

            name = model.names[c]
            kind = "motorcycle" if name == "motorcycle" else "car"

            if car_id in prev_cy:
                if prev_cy[car_id] > line_y >= cy and car_id not in crossed:
                    count_up[kind] +=1
                    crossed.add(car_id)
                elif prev_cy[car_id] < line_y <= cy and car_id not in crossed:
                    count_down[kind] +=1
                    crossed.add(car_id)
                
            prev_cy[car_id] = cy
            
            if car_id not in seen:
                seen[car_id]={"first":now , "last":now , "frames":0 , "type":kind}
            seen[car_id]["last"] = now
            seen[car_id]["frames"] +=1
    img = r.plot()
    cv2.rectangle(img, (rx1,ry1), (rx2,ry2), (0,255,0), 2)
    cv2.line(img , (0,line_y) , (img.shape[1] , line_y) , (0,0,255) , 2)
    
    cv2.putText(img , f"up: {count_up} down: {count_down}" , (10 , 30) , cv2.FONT_HERSHEY_SIMPLEX , 0.8 , (0,255,255) , 1)

    cv2.imshow("track",img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
for car_id in seen:
    first = seen[car_id]["first"]
    last = seen[car_id]["last"]
    print("ID:" ,car_id, "stay:",round(last - first, 1), "sec", "frames:",seen[car_id]["frames"])
print("total catrs(all IDs):", len(seen))

real = [i for i in seen if seen[i]["frames"] >= 5]
print("total cars:", len(real))

BASE = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE,'cars.csv')
cv2.destroyAllWindows()
with open(csv_path, "w" , newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id" , "enter_sec" , "exit_sec" , "stay_sec" , "frames"])
    for car_id in real:
        first = seen[car_id]["first"]
        last = seen[car_id]["last"]
        writer.writerow([
            car_id,
            round(first,2),
            round(last,2),
            round(last - first , 2),
            seen[car_id]["frames"]
        ])



print("up:" , count_up , "down:" , count_down)

print(Counter(seen[i]["type"] for i in seen))

print(det_classes)