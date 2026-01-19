# -*- coding: utf-8 -*-
# @Author  : ISAT

import os
from json import dump

import cv2
import imgviz
import numpy as np
import yaml
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import QThread, pyqtSignal

from ISAT.configs import CONTOURMode
from ISAT.ui.yolo_auto_segment import Ui_YOLOAutoSegmentDialog


class YOLOAutoSegmentThread(QThread):
    message = pyqtSignal(int, int, str)

    def __init__(self, mainwindow):
        super(YOLOAutoSegmentThread, self).__init__()
        self.mainwindow = mainwindow
        self.cancel = False
        self.image_dir = None
        self.yolo_model_path = None
        self.save_dir = None
        self.conf_threshold = 0.25

    def run(self):
        # Load YOLO model
        try:
            from ultralytics import YOLO
            self.message.emit(-1, -1, "Loading YOLO model...")
            yolo_model = YOLO(self.yolo_model_path)
            self.message.emit(-1, -1, "YOLO model loaded successfully!")
        except ImportError:
            self.message.emit(-1, -1, "Error: ultralytics not installed. Please run: pip install ultralytics")
            return
        except Exception as e:
            self.message.emit(-1, -1, f"Error loading YOLO model: {e}")
            return

        # Get image list
        image_names = []
        cates = set()
        suffixes = tuple(
            [
                "{}".format(fmt.data().decode("ascii").lower())
                for fmt in QtGui.QImageReader.supportedImageFormats()
            ]
        )
        for f in os.listdir(self.image_dir):
            if f.lower().endswith(suffixes):
                image_names.append(f)
        image_names.sort()
        images_num = len(image_names)

        if images_num == 0:
            self.message.emit(-1, -1, "Error: No images found in the directory.")
            return

        for index, image_name in enumerate(image_names):
            if self.cancel:
                self.message.emit(-1, -1, "Cancelled!")
                return

            self.message.emit(index + 1, images_num, f"Processing: {image_name}")
            image_path = os.path.join(self.image_dir, image_name)

            # YOLO detection
            try:
                self.message.emit(-1, -1, "YOLO detecting...")
                results = yolo_model(image_path, conf=self.conf_threshold, verbose=False)
                result = results[0]
                boxes = result.boxes

                if len(boxes) == 0:
                    self.message.emit(-1, -1, f"No objects detected in {image_name}")
                    continue

            except Exception as e:
                self.message.emit(-1, -1, f"YOLO detection error: {e}")
                continue

            # SAM encoding
            try:
                self.message.emit(-1, -1, "SAM encoding...")
                image_data = np.array(Image.open(image_path))
                self.mainwindow.segany.set_image(image_data)
            except Exception as e:
                self.message.emit(-1, -1, f"SAM error when encoding image: {e}")
                continue

            # Get image dimensions
            height, width = image_data.shape[:2]
            depth = image_data.shape[2] if len(image_data.shape) == 3 else 1

            # Build ISAT dataset
            dataset = {
                "info": {
                    "description": "ISAT",
                    "folder": self.image_dir,
                    "name": image_name,
                    "width": width,
                    "height": height,
                    "depth": depth,
                    "note": ""
                },
                "objects": []
            }

            # Process each detected box
            for group, box in enumerate(boxes):
                # Get box coordinates and class
                xyxy = box.xyxy[0].cpu().numpy()
                xmin, ymin, xmax, ymax = xyxy
                cls_id = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())

                # Get class name from YOLO model
                class_name = yolo_model.names[cls_id]
                cates.add(class_name)

                self.message.emit(-1, -1, f"  Segmenting: {class_name} (conf: {conf:.2f})")

                # SAM segmentation with box prompt
                try:
                    masks = self.mainwindow.segany.predict_with_box_prompt(
                        box=np.array([xmin, ymin, xmax, ymax])
                    )
                except Exception as e:
                    self.message.emit(-1, -1, f"SAM segmentation error: {e}")
                    continue

                # Process mask to contours
                masks = masks.astype("uint8") * 255
                h, w = masks.shape[-2:]
                masks = masks.reshape(h, w)

                if self.mainwindow.scene.contour_mode == CONTOURMode.SAVE_ALL:
                    contours, hierarchy = cv2.findContours(
                        masks, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS
                    )
                else:
                    contours, hierarchy = cv2.findContours(
                        masks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS
                    )

                if self.mainwindow.scene.contour_mode == CONTOURMode.SAVE_MAX_ONLY:
                    if len(contours) > 0:
                        largest_contour = max(contours, key=cv2.contourArea)
                        contours = [largest_contour]

                for _, contour in enumerate(contours):
                    if len(contour) < 3:
                        continue

                    # Apply polygon simplification
                    if self.mainwindow.cfg["software"]["use_polydp"]:
                        epsilon_factor = 0.001
                        epsilon = epsilon_factor * cv2.arcLength(contour, True)
                        contour = cv2.approxPolyDP(contour, epsilon, True)

                    obj = {
                        "category": class_name,
                        "group": group + 1,
                        "segmentation": [
                            (int(point[0][0]), int(point[0][1])) for point in contour
                        ],
                        "area": float(cv2.contourArea(contour)),
                        "layer": group + 1,
                        "bbox": [float(xmin), float(ymin), float(xmax), float(ymax)],
                        "iscrowd": False,
                        "note": f"conf: {conf:.3f}"
                    }
                    dataset["objects"].append(obj)

            # Save ISAT JSON
            try:
                save_path = os.path.join(
                    self.save_dir, ".".join(image_name.split(".")[:-1]) + ".json"
                )
                with open(save_path, "w", encoding="utf-8") as f:
                    dump(dataset, f, indent=4, ensure_ascii=False)
                self.message.emit(-1, -1, f"Saved: {os.path.basename(save_path)}")
            except Exception as e:
                self.message.emit(-1, -1, f"Save ISAT JSON error: {e}")

        # Save category file
        try:
            cmap = imgviz.label_colormap()
            cates = list(cates)
            cates = sorted(cates)
            categories = []
            for index, cat in enumerate(cates):
                r, g, b = cmap[index + 1]
                categories.append(
                    {
                        "name": cat if isinstance(cat, str) else str(cat),
                        "color": "#{:02x}{:02x}{:02x}".format(r, g, b),
                    }
                )
            s = yaml.dump({"label": categories}, allow_unicode=True)
            with open(os.path.join(self.save_dir, "isat.yaml"), "w", encoding="utf-8") as f:
                f.write(s)
            self.message.emit(-1, -1, "Saved: isat.yaml (category file)")
        except Exception as e:
            self.message.emit(-1, -1, f"Save ISAT yaml error: {e}")

        self.message.emit(-1, -1, "=== All tasks completed! ===")


class YOLOAutoSegmentDialog(QtWidgets.QDialog, Ui_YOLOAutoSegmentDialog):
    def __init__(self, parent, mainwindow):
        super(YOLOAutoSegmentDialog, self).__init__(parent)
        self.setupUi(self)
        self.mainwindow = mainwindow
        self.image_dir = None
        self.yolo_model_path = None
        self.save_dir = None

        self.yolo_auto_segment_thread = YOLOAutoSegmentThread(self.mainwindow)
        self.yolo_auto_segment_thread.message.connect(self.print_message)
        self.pushButton_close.clicked.connect(self.close)

        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.init_connect()

    def open_dir(self):
        dir_path = QtWidgets.QFileDialog.getExistingDirectory(self, caption="Open directory")
        if self.sender() == self.pushButton_image_dir:
            lineEdit = self.lineEdit_image_dir
        elif self.sender() == self.pushButton_save_dir:
            lineEdit = self.lineEdit_save_dir
        else:
            return
        if dir_path:
            lineEdit.setText(dir_path)
        else:
            lineEdit.clear()

    def open_model_file(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            caption="Select YOLO model",
            filter="YOLO Model (*.pt);;All Files (*)"
        )
        if file_path:
            self.lineEdit_yolo_model.setText(file_path)
        else:
            self.lineEdit_yolo_model.clear()

    def start(self):
        self.yolo_auto_segment_thread.cancel = False

        self.image_dir = self.lineEdit_image_dir.text()
        self.yolo_model_path = self.lineEdit_yolo_model.text()
        self.save_dir = self.lineEdit_save_dir.text()

        if self.image_dir == "" or self.yolo_model_path == "" or self.save_dir == "":
            self.textBrowser.append(
                "Error: Image directory / YOLO model / Save directory is not set."
            )
            return

        if not os.path.exists(self.image_dir):
            self.textBrowser.append(f"Error: Image directory does not exist: {self.image_dir}")
            return

        if not os.path.exists(self.yolo_model_path):
            self.textBrowser.append(f"Error: YOLO model file does not exist: {self.yolo_model_path}")
            return

        # Create save directory if not exists
        os.makedirs(self.save_dir, exist_ok=True)

        self.yolo_auto_segment_thread.image_dir = self.image_dir
        self.yolo_auto_segment_thread.yolo_model_path = self.yolo_model_path
        self.yolo_auto_segment_thread.save_dir = self.save_dir
        self.yolo_auto_segment_thread.conf_threshold = self.doubleSpinBox_conf.value()

        self.textBrowser.clear()
        self.progressBar.setValue(0)
        self.yolo_auto_segment_thread.start()

    def cancel(self):
        self.yolo_auto_segment_thread.cancel = True

    def print_message(self, index, total, message):
        if index > 0:
            self.progressBar.setValue(index)
        if total > 0:
            self.progressBar.setMaximum(total)
        if message:
            progress_str = (
                f"{index:>8}/{total:<8}" if (index > 0 and total > 0) else " " * 17
            )
            self.textBrowser.append(f"{progress_str} | {message}")
            print(f"{progress_str} | {message}")

    def init_connect(self):
        self.pushButton_image_dir.clicked.connect(self.open_dir)
        self.pushButton_yolo_model.clicked.connect(self.open_model_file)
        self.pushButton_save_dir.clicked.connect(self.open_dir)
        self.pushButton_start.clicked.connect(self.start)
        self.pushButton_cancel.clicked.connect(self.cancel)
