import cv2
import numpy as np
import easyocr
import imutils
import tkinter as tk
from tkinter import messagebox, scrolledtext
import threading
import datetime
import json
import os

# Initialize the OCR reader
reader = easyocr.Reader(['en'])

# Video file input
video_file_path = r"D:\number plate project video\VID20241003102734.mp4"

root = tk.Tk()
root.title("Number Plate Detection Results")
result_var = tk.StringVar()
result_label = tk.Label(root, textvariable=result_var, font=("Helvetica", 16))
result_label.pack(pady=20)


def update_results(detected_texts):
    if detected_texts:
        root.after(0, result_var.set, "\n".join(detected_texts))


def save_detected_number(number):
    data = []
    if os.path.exists("detected_numbers.json"):
        with open("detected_numbers.json", "r") as file:
            data = json.load(file)

    if number not in [entry["number"] for entry in data]:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        data.append({"number": number, "timestamp": timestamp})
        with open("detected_numbers.json", "w") as file:
            json.dump(data, file, indent=4)


def retrieve_detected_numbers():
    if os.path.exists("detected_numbers.json"):
        with open("detected_numbers.json", "r") as file:
            data = json.load(file)
        return data
    return []


def delete_stored_numbers():
    if os.path.exists("detected_numbers.json"):
        os.remove("detected_numbers.json")
        messagebox.showinfo("Delete Stored Numbers", "All stored numbers have been deleted.")
    else:
        messagebox.showinfo("Delete Stored Numbers", "No numbers to delete.")


def show_stored_numbers():
    data = retrieve_detected_numbers()
    scroll_window = tk.Toplevel(root)
    scroll_window.title("Stored Numbers")

    if data:
        stored_numbers = "\n".join([f"{entry['timestamp']}: {entry['number']}" for entry in data])
    else:
        stored_numbers = "No numbers detected yet."

    text_area = scrolledtext.ScrolledText(scroll_window, wrap=tk.WORD, width=50, height=15, font=("Helvetica", 12))
    text_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
    text_area.insert(tk.INSERT, stored_numbers)
    text_area.configure(state='disabled')


retrieve_button = tk.Button(root, text="Show Stored Numbers", command=show_stored_numbers)
retrieve_button.pack(pady=5)
delete_button = tk.Button(root, text="Delete Stored Numbers", command=delete_stored_numbers)
delete_button.pack(pady=5)

# Start video capture from the video file
cap = cv2.VideoCapture(video_file_path)
if not cap.isOpened():
    messagebox.showerror("Error", "Video file not accessible.")
    root.quit()
    exit()


def run_detection():
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = imutils.resize(frame, width=600)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(bfilter, 30, 200)

        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        detected_texts = []
        best_text = ""
        best_confidence = 0

        for contour in contours:
            approx = cv2.approxPolyDP(contour, 10, True)
            if len(approx) == 4:
                mask = np.zeros(gray.shape, np.uint8)
                cv2.drawContours(mask, [approx], 0, 255, -1)

                (x, y) = np.where(mask == 255)
                (x1, y1) = (np.min(x), np.min(y))
                (x2, y2) = (np.max(x), np.max(y))
                cropped_image = gray[x1:x2 + 1, y1:y2 + 1]

                # Perform OCR on every 10th frame to reduce computation
                if frame_count % 10 == 0:
                    try:
                        result = reader.readtext(cropped_image)
                    except Exception as e:
                        result = []
                        print(f"Error during OCR: {e}")

                    for (bbox, text, prob) in result:
                        if prob > 0.5:  # Confidence threshold to reduce false positives
                            detected_texts.append(text)

                            if prob > best_confidence:
                                best_text = text
                                best_confidence = prob

                            (top_left, top_right, bottom_right, bottom_left) = bbox
                            top_left = tuple(map(int, top_left))
                            bottom_right = tuple(map(int, bottom_right))
                            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)
                            cv2.putText(frame, text, (top_left[0], top_left[1] - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if best_text:
            update_results([best_text])
            save_detected_number(best_text)

        cv2.imshow("Live Number Plate Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    root.quit()


detection_thread = threading.Thread(target=run_detection)
detection_thread.start()

root.mainloop()
