# -*- coding: utf-8 -*-

# YOLO Auto Segment UI

from PyQt5 import QtCore, QtGui, QtWidgets


class Ui_YOLOAutoSegmentDialog(object):
    def setupUi(self, Dialog):
        Dialog.setObjectName("Dialog")
        Dialog.resize(1280, 720)
        font = QtGui.QFont()
        font.setFamily("Times New Roman")
        font.setPointSize(12)
        Dialog.setFont(font)
        self.verticalLayout = QtWidgets.QVBoxLayout(Dialog)
        self.verticalLayout.setObjectName("verticalLayout")

        # Image directory
        self.widget = QtWidgets.QWidget(Dialog)
        self.widget.setObjectName("widget")
        self.horizontalLayout = QtWidgets.QHBoxLayout(self.widget)
        self.horizontalLayout.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout.setObjectName("horizontalLayout")
        self.lineEdit_image_dir = QtWidgets.QLineEdit(self.widget)
        self.lineEdit_image_dir.setObjectName("lineEdit_image_dir")
        self.horizontalLayout.addWidget(self.lineEdit_image_dir)
        self.pushButton_image_dir = QtWidgets.QPushButton(self.widget)
        self.pushButton_image_dir.setObjectName("pushButton_image_dir")
        self.horizontalLayout.addWidget(self.pushButton_image_dir)
        self.verticalLayout.addWidget(self.widget)

        # YOLO model file
        self.widget_2 = QtWidgets.QWidget(Dialog)
        self.widget_2.setObjectName("widget_2")
        self.horizontalLayout_2 = QtWidgets.QHBoxLayout(self.widget_2)
        self.horizontalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_2.setObjectName("horizontalLayout_2")
        self.lineEdit_yolo_model = QtWidgets.QLineEdit(self.widget_2)
        self.lineEdit_yolo_model.setObjectName("lineEdit_yolo_model")
        self.horizontalLayout_2.addWidget(self.lineEdit_yolo_model)
        self.pushButton_yolo_model = QtWidgets.QPushButton(self.widget_2)
        self.pushButton_yolo_model.setObjectName("pushButton_yolo_model")
        self.horizontalLayout_2.addWidget(self.pushButton_yolo_model)
        self.verticalLayout.addWidget(self.widget_2)

        # Save directory
        self.widget_3 = QtWidgets.QWidget(Dialog)
        self.widget_3.setObjectName("widget_3")
        self.horizontalLayout_3 = QtWidgets.QHBoxLayout(self.widget_3)
        self.horizontalLayout_3.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_3.setObjectName("horizontalLayout_3")
        self.lineEdit_save_dir = QtWidgets.QLineEdit(self.widget_3)
        self.lineEdit_save_dir.setObjectName("lineEdit_save_dir")
        self.horizontalLayout_3.addWidget(self.lineEdit_save_dir)
        self.pushButton_save_dir = QtWidgets.QPushButton(self.widget_3)
        self.pushButton_save_dir.setObjectName("pushButton_save_dir")
        self.horizontalLayout_3.addWidget(self.pushButton_save_dir)
        self.verticalLayout.addWidget(self.widget_3)

        # Confidence threshold
        self.widget_conf = QtWidgets.QWidget(Dialog)
        self.widget_conf.setObjectName("widget_conf")
        self.horizontalLayout_conf = QtWidgets.QHBoxLayout(self.widget_conf)
        self.horizontalLayout_conf.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_conf.setObjectName("horizontalLayout_conf")
        self.label_conf = QtWidgets.QLabel(self.widget_conf)
        self.label_conf.setObjectName("label_conf")
        self.horizontalLayout_conf.addWidget(self.label_conf)
        self.doubleSpinBox_conf = QtWidgets.QDoubleSpinBox(self.widget_conf)
        self.doubleSpinBox_conf.setMinimum(0.01)
        self.doubleSpinBox_conf.setMaximum(1.0)
        self.doubleSpinBox_conf.setSingleStep(0.05)
        self.doubleSpinBox_conf.setValue(0.25)
        self.doubleSpinBox_conf.setObjectName("doubleSpinBox_conf")
        self.horizontalLayout_conf.addWidget(self.doubleSpinBox_conf)
        spacerItem_conf = QtWidgets.QSpacerItem(40, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.horizontalLayout_conf.addItem(spacerItem_conf)
        self.verticalLayout.addWidget(self.widget_conf)

        # Description label
        self.label = QtWidgets.QLabel(Dialog)
        self.label.setObjectName("label")
        self.label.setWordWrap(True)
        self.verticalLayout.addWidget(self.label)

        # Text browser for logs
        self.textBrowser = QtWidgets.QTextBrowser(Dialog)
        self.textBrowser.setMinimumSize(QtCore.QSize(0, 0))
        font = QtGui.QFont()
        font.setFamily("Consolas")
        font.setPointSize(10)
        self.textBrowser.setFont(font)
        self.textBrowser.setObjectName("textBrowser")
        self.verticalLayout.addWidget(self.textBrowser)

        # Progress bar
        self.progressBar = QtWidgets.QProgressBar(Dialog)
        self.progressBar.setProperty("value", 0)
        self.progressBar.setObjectName("progressBar")
        self.verticalLayout.addWidget(self.progressBar)

        # Buttons
        self.widget_4 = QtWidgets.QWidget(Dialog)
        self.widget_4.setObjectName("widget_4")
        self.horizontalLayout_4 = QtWidgets.QHBoxLayout(self.widget_4)
        self.horizontalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_4.setObjectName("horizontalLayout_4")
        spacerItem = QtWidgets.QSpacerItem(461, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.horizontalLayout_4.addItem(spacerItem)
        self.pushButton_start = QtWidgets.QPushButton(self.widget_4)
        self.pushButton_start.setObjectName("pushButton_start")
        self.horizontalLayout_4.addWidget(self.pushButton_start)
        self.pushButton_cancel = QtWidgets.QPushButton(self.widget_4)
        self.pushButton_cancel.setObjectName("pushButton_cancel")
        self.horizontalLayout_4.addWidget(self.pushButton_cancel)
        self.pushButton_close = QtWidgets.QPushButton(self.widget_4)
        self.pushButton_close.setObjectName("pushButton_close")
        self.horizontalLayout_4.addWidget(self.pushButton_close)
        self.verticalLayout.addWidget(self.widget_4)

        self.retranslateUi(Dialog)
        QtCore.QMetaObject.connectSlotsByName(Dialog)

    def retranslateUi(self, Dialog):
        _translate = QtCore.QCoreApplication.translate
        Dialog.setWindowTitle(_translate("Dialog", "YOLO Detection + SAM Segmentation"))
        self.lineEdit_image_dir.setPlaceholderText(_translate("Dialog", "Image directory"))
        self.pushButton_image_dir.setText(_translate("Dialog", "Image Dir"))
        self.lineEdit_yolo_model.setPlaceholderText(_translate("Dialog", "YOLO model file (.pt)"))
        self.pushButton_yolo_model.setText(_translate("Dialog", "YOLO Model"))
        self.lineEdit_save_dir.setPlaceholderText(_translate("Dialog", "ISAT JSON save directory"))
        self.pushButton_save_dir.setText(_translate("Dialog", "Save Dir"))
        self.label_conf.setText(_translate("Dialog", "Confidence Threshold:"))
        self.label.setText(_translate("Dialog", "Auto segment: Use YOLO model to detect objects, then use SAM to segment.\n('contour_mode' and 'use_polydp' also affect the results.)"))
        self.pushButton_start.setText(_translate("Dialog", "&Start"))
        self.pushButton_cancel.setText(_translate("Dialog", "Cancel"))
        self.pushButton_close.setText(_translate("Dialog", "&Close"))
