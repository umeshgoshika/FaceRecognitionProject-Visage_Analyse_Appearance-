import os
import cv2
import csv
import torch
import numpy as np
from datetime import datetime
from PIL import Image
from flask import Flask, render_template, Response, request, redirect, url_for, flash, jsonify
from facenet_pytorch import MTCNN, InceptionResnetV1
import pandas as pd
import time
from openpyxl import Workbook, load_workbook

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
ATTENDANCE_FILE_1 = "attendance.xlsx"
REGISTRATION_FILE = "registrations.xlsx"


def get_student_info(unique_id):
    response_dict = {}
    if not os.path.exists(REGISTRATION_FILE):
        return response_dict
    else:
        registrations_df = pd.read_excel(REGISTRATION_FILE, engine="openpyxl")
        if "unique_id" in registrations_df.columns:
            registrations_df["unique_id"] = registrations_df["unique_id"].astype("str")
            temp_registrations_df = registrations_df[registrations_df["unique_id"].isin([str(unique_id)])]
            if len(temp_registrations_df) > 0:
                response_dict = {"name": temp_registrations_df.iloc[0]["Full Name"],
                        "id":  temp_registrations_df.iloc[0]["ID"]}

    return response_dict



unique_id = "1740240369329677"
get_student_info(unique_id)