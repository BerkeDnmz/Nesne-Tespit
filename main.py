from PyQt5 import QtCore, QtGui, QtWidgets, uic
from tkinter import filedialog
import sys, cv2, face_recognition
from PyQt5.QtGui import QImage, QPixmap, QIcon
from PyQt5.QtCore import QThread, pyqtSignal, Qt
import numpy as np

class VideoProcessor(QtCore.QThread):
    finished = QtCore.pyqtSignal()

    def __init__(self, path, patienceLevel, stillnessLevel):
        super(VideoProcessor, self).__init__()
        self.path = path
        self.patienceLevel = patienceLevel
        self.stillnessLevel = stillnessLevel

    def run(self):
        patience = 0
        onRecord = False
        parts = []
        frameCount = 0
        fStart = 0
        fEnd = 0
        cap = cv2.VideoCapture(self.path)
        
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        sensibility = 1  # Hareket tespiti hassasiyeti
        min_area = 10    # Nesne olarak kabul edilecek minimum alan
        min_distance = 40
        min_area_difference = 1000
        old_frame = None
        
        movement_dict = {}
        no_movement_frames = {}
        stationary_objects = []
        
        # CamShift izleyici için parametreler
        track_window = None
        roi_hist = None
        term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        object_trackers = {}  # Nesne takipçileri
        
        while (cap.isOpened()):
            ret, frame = cap.read()

            if not ret:
                break
            if(frameCount % self.window.speed_level.value() != 0):
                frameCount += 1
                continue

            frame = cv2.resize(frame, (540, 380), fx=0, fy=0, interpolation=cv2.INTER_CUBIC)
            patience -= 1
            
            
            if(self.window.cb_face.isChecked()):
                face_locations = face_recognition.face_locations(frame)

                for face_location in face_locations:
                    top, right, bottom, left = face_location
                    frame = cv2.rectangle(frame, (right, top), (left, bottom), color=(0, 0, 255), thickness=2)
                    patience = self.patienceLevel
            
            if(self.window.cb_body.isChecked()):
                regions, _ = hog.detectMultiScale(frame, winStride=(8, 8), padding=(32, 32), scale=1.05)
                
                for (x, y, w, h) in regions:
                    pad_w, pad_h = int(0.15 * w), int(0.05 * h)
                    cv2.rectangle(frame, (x + pad_w, y + pad_h), (x + w - pad_w, y + h - pad_h), (255, 0, 0), thickness=2)
                    patience = self.patienceLevel
                    
            if(self.window.cb_background.isChecked()):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if old_frame is None:
                    old_frame = gray
                    continue
                
                # Optik akış algoritmasını uygula
                flow = cv2.calcOpticalFlowFarneback(old_frame, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            
                # Hareket tespiti
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                motion_mask = mag > sensibility
            
                # Hareketli bölgeleri belirle
                motion_regions = cv2.bitwise_and(frame, frame, mask=motion_mask.astype(np.uint8))
            
                # Hareketli bölgeleri işle
                motion_gray = cv2.cvtColor(motion_regions, cv2.COLOR_BGR2GRAY)
                _, motion_thresh = cv2.threshold(motion_gray, 50, 255, cv2.THRESH_BINARY)
            
                # Nesne tespiti
                contours, _ = cv2.findContours(motion_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
                rectangles = []
                for contour in contours:
                    # Alanı kontrol et
                    if cv2.contourArea(contour) < min_area:
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    rectangles.append((x, y, w, h))
            
                # Dikdörtgenleri birleştir
                merged_rectangles = self.window.merge_rectangles(rectangles, min_distance, min_area_difference)
            
                for rect in merged_rectangles:
                    x, y, w, h = rect
                    obj_id = (x, y, w, h)
                    if obj_id in movement_dict:
                        no_movement_frames[obj_id] += 1
                    else:
                        movement_dict[obj_id] = frameCount
                        no_movement_frames[obj_id] = 0
                        
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), thickness=2)
                    patience = self.patienceLevel
                    
                    # CamShift izleyici başlat
                    if obj_id not in object_trackers:
                        track_window = (x, y, w, h)
                        roi = frame[y:y+h, x:x+w]
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        mask = cv2.inRange(hsv_roi, np.array((0., 60., 32.)), np.array((180., 255., 255.)))
                        roi_hist = cv2.calcHist([hsv_roi], [0], mask, [180], [0, 180])
                        cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)
                        object_trackers[obj_id] = (track_window, roi_hist)
                    
                    # CamShift ile nesneyi takip et
                    else:
                        (track_window, roi_hist) = object_trackers[obj_id]
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        dst = cv2.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)
                        ret, track_window = cv2.CamShift(dst, track_window, term_crit)
                        
                        # Dikdörtgen sınırlarını güncelle
                        pts = cv2.boxPoints(ret)
                        pts = np.int0(pts)
                        cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
                        cv2.putText(frame, 'Supheli', (pts[0][0], pts[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        x, y, w, h = track_window
                        obj_id = (x, y, w, h)
                        object_trackers[obj_id] = (track_window, roi_hist)
                        
                if(self.window.cb_move_control.isChecked()):
                    for obj_id in list(no_movement_frames.keys()):
                        if no_movement_frames[obj_id] > self.stillnessLevel:
                            print(f"Nesne {obj_id} {self.stillnessLevel} süreliğine durdu!")
                            if obj_id not in stationary_objects:
                                stationary_objects.append(obj_id)
                            del movement_dict[obj_id]
                            del no_movement_frames[obj_id]

            # Kalıcı olarak saklanan hareketsiz nesneleri çiz
            stationary_objects = self.window.merge_rectangles(stationary_objects, min_distance, min_area_difference)
            for rect in stationary_objects:
                x, y, w, h = rect
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), thickness=2)
                cv2.putText(frame, 'Supheli Son Konum', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # Video kaydı işlemleri
            if patience > 0 and not onRecord:
                onRecord = True
                fStart = frameCount
                print("Kayıt başladı!")
            
            elif patience <= 0 and onRecord:
                onRecord = False
                fEnd = frameCount
                parts.append((fStart, fEnd))
                print("Kayıt sona erdi!")
                
                if self.window.cb1.isChecked():
                    self.window.createVideo(parts[0][0], parts[0][1], self.path)
                    parts.clear()

            frameCount += 1

            height, width, channel = frame.shape
            bytesPerLine = 3 * width
            qImg = QtGui.QImage(frame.data, width, height, bytesPerLine, QtGui.QImage.Format_RGB888).rgbSwapped()
            pixmap = QtGui.QPixmap.fromImage(qImg)
            self.window.frame.setPixmap(pixmap)
            
            if cv2.waitKey(1) == ord('q'):
                break
            
            while not self.window.isVideoPlaying:
                pass

        # Video kaydı bitiş işlemleri
        if onRecord:
            fEnd = frameCount
            parts.append((fStart, fEnd))
            print("Kayıt sona erdi!")
            
            if self.window.cb1.isChecked():
                self.window.createVideo(parts[0][0], parts[0][1], self.path)
            else:
                for i in range(len(parts)):
                    self.window.createVideo(parts[i][0], parts[i][1], self.path)
            
        cap.release()
        cv2.destroyAllWindows()
        print("Bütün video incelendi")

        self.finished.emit()

class Ui(QtWidgets.QMainWindow):
    isVideoPlaying = True
    
    def __init__(self):
        super(Ui, self).__init__()
        uic.loadUi('form.ui', self)
        
        self.find_button.setIcon(QIcon('Icons/m_glass.png'))
        self.find_button.setIconSize(QtCore.QSize(35,35))
        self.save_button.setIcon(QIcon('Icons/m_glass.png'))
        self.save_button.setIconSize(QtCore.QSize(35,35))
        self.pause_button.setIcon(QIcon('Icons/pause.png'))
        self.pause_button.setIconSize(QtCore.QSize(35,35))
        
        self.find_button.clicked.connect(self.findFile)
        self.save_button.clicked.connect(self.saveFile)
        self.start_button.clicked.connect(self.startRecognition)
        self.pause_button.clicked.connect(self.pause)

        self.show()

    def findFile(self):
        filename = filedialog.askopenfilename()
        if filename:
            self.lbl_path.setText(filename)
            
    def saveFile(self):
        filename = filedialog.askdirectory()
        if filename:
            self.lbl_path_2.setText(filename)

    def startRecognition(self):
        self.videoProcessor = VideoProcessor(self.lbl_path.text(), self.patience_level.value(), self.still_patience.value())
        self.videoProcessor.window = self
        self.videoProcessor.start()

    def createVideo(self, start, end, path):
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        if not ret:
            print("Video dosyası okunamadı.")
            return
        h, w, _ = frame.shape
        newPath = self.lbl_path_2.text()+"/"
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        video = cv2.VideoWriter(newPath+f"part{start}-{end}.avi", fourcc, 20.0, (w, h))
        
        f = 0
        while ret:
            ret, frame = cap.read()
            if start <= f <= end:
                video.write(frame)
            f += 1
                    
        video.release()

        cap.release()
        
    
    def pause(self):
        if(self.isVideoPlaying):
            self.pause_button.setIcon(QIcon('Icons/play.png'))
            self.isVideoPlaying = False
        else:
            self.pause_button.setIcon(QIcon('Icons/pause.png'))
            self.isVideoPlaying = True
            
    def merge_rectangles(self, rectangles, min_distance, min_area_difference):
        merged_rectangles = []
    
        for rect in rectangles:
            merged = False
            for i, merged_rect in enumerate(merged_rectangles):
                # Karelerin merkezlerinin mesafesini hesapla
                center_dist = np.sqrt((rect[0] - merged_rect[0])**2 + (rect[1] - merged_rect[1])**2)
                # Karelerin alan farkını hesapla
                area_diff = abs(rect[2] * rect[3] - merged_rect[2] * merged_rect[3])
                # Eğer yeterince yakınsa ve alan farkı küçükse, birleştir
                if center_dist < min_distance and area_diff < min_area_difference:
                    x = min(rect[0], merged_rect[0])
                    y = min(rect[1], merged_rect[1])
                    w = max(rect[0] + rect[2], merged_rect[0] + merged_rect[2]) - x
                    h = max(rect[1] + rect[3], merged_rect[1] + merged_rect[3]) - y
                    merged_rectangles[i] = (x, y, w, h)
                    merged = True
                    break
            if not merged:
                merged_rectangles.append(rect)
    
        return merged_rectangles

app = QtWidgets.QApplication(sys.argv)
window = Ui()
app.exec_()