from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import pickle

# Initialize app
app = Flask(__name__)

# Load model, scaler, encoder
model,scaler,label_encoder = joblib.load('random_forest_model.pkl')
print(model)