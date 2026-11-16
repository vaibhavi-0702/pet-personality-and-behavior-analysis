from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os
import numpy as np
from PIL import Image


# --- IMPORT TENSORFLOW ---
import tensorflow as tf

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-super-secret-key-123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fursense.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

# --- LOAD YOUR NEW MODEL ---
# Ensure 'fursense_model_v2.h5' is in the same folder as app.py
try:
    model = tf.keras.models.load_model('fursense_model_v2.h5')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"⚠️ Warning: Model not found. Predictions will fail. Error: {e}")
    model = None

# --- DATABASE MODELS ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    pet_name = db.Column(db.String(50))
    pet_breed = db.Column(db.String(50))
    pet_age = db.Column(db.Integer)
    pet_gender = db.Column(db.String(20))
    predictions = db.relationship('Prediction', backref='owner', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    behavior = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    date = db.Column(db.DateTime, default=db.func.current_timestamp())
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()

# --- ROUTES ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        pet_name = request.form.get('pet_name')
        pet_breed = request.form.get('pet_breed')
        pet_age = request.form.get('pet_age')
        pet_gender = request.form.get('pet_gender')

        user_exists = User.query.filter_by(email=email).first()
        if user_exists:
            flash('Email already exists!', 'error')
            return redirect(url_for('register'))

        new_user = User(
            email=email, 
            password=generate_password_hash(password, method='pbkdf2:sha256'),
            pet_name=pet_name, pet_breed=pet_breed, pet_age=pet_age, pet_gender=pet_gender
        )
        db.session.add(new_user)
        db.session.commit()
        login_user(new_user)
        return redirect(url_for('home'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password', 'error')
            
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/history')
@login_required
def history():
    user_predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.date.desc()).all()
    return render_template('history.html', predictions=user_predictions)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    
    try:
        # 1. Process the image
        img = Image.open(file).convert('RGB')
        img = img.resize((224, 224))  # Model expects 224x224
        img_array = np.array(img) / 255.0 # Normalize
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
        
        # 2. Predict using REAL model
        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions)
        
        # 3. Map index to class name
        # IMPORTANT: This MUST match the alphabetical order of your dataset folders!
        class_names = ['Angry', 'Happy', 'Relaxed', 'Sad'] 
        
        behavior = class_names[predicted_class_index]
        confidence = round(float(np.max(predictions) * 100), 1)

        # 4. Save to Database
        new_prediction = Prediction(behavior=behavior, confidence=confidence, user_id=current_user.id)
        db.session.add(new_prediction)
        db.session.commit()

        return jsonify({'behavior': behavior, 'confidence': confidence})
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': 'Failed to process image'}), 500
# Add this import at the top of app.py
from chatbot_engine import get_chatbot_response

# ... (keep your other routes) ...

@app.route('/chatbot', methods=['POST'])
def chatbot():
    data = request.json
    msg = data.get('message', '')
    
    if not msg:
        return jsonify({'response': "Please type a message so I can help!"})
        
    # This calls the smart NLP engine
    response = get_chatbot_response(msg)
    
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)