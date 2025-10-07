from ultralytics import YOLO
import cv2
import os
import csv

def main():
    print("[DEBUG] main() started")
    # load yolov11 model
    model = YOLO('yolo11n.pt')

    # load video
    video_path = './data/test.mp4'
    cap = cv2.VideoCapture(video_path)

    # setup result csv writer
    output_csv_path = './results/detections.csv'
    csv_file = open(output_csv_path, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        'frame', 'timestamp_sec', 'object_id', 'class_id', 'class_name',
        'confidence', 'x1', 'y1', 'x2', 'y2'
    ])

    # setup writer
    output_path = './results/test_labeled.mp4'
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    ret = True
    # read frames
    while ret:
        ret, frame = cap.read()

        if ret:

            # detect objects
            # track objects
            results = model.track(frame, persist=True)

            # plot results
            # cv2.rectangle
            # cv2.putText
            frame_ = results[0].plot()

            writer.write(frame_)

                # Get result data
            if results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    conf = float(boxes.conf[i].item())
                    xyxy = boxes.xyxy[i].tolist()
                    x1, y1, x2, y2 = [round(float(x), 2) for x in xyxy]
                    track_id = int(boxes.id[i].item()) if boxes.id is not None else -1
                    cls_name = model.names[cls_id]

                    # Write to CSV
                    csv_writer.writerow([
                        frame_idx,
                        round(frame_idx / fps, 2),  # timestamp in seconds
                        track_id,
                        cls_id,
                        cls_name,
                        round(conf, 4),
                        x1, y1, x2, y2
                    ])

            # visualize
            #cv2.imshow('frame', frame_)
            #if cv2.waitKey(5) & 0xFF == ord('q'):
            #    break

            frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()