from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os
import numpy as np
from PIL import Image
import tensorflow as tf

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-super-secret-key-123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fursense.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

# --- LOAD MODEL ---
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
        img = Image.open(file).convert('RGB')
        img = img.resize((224, 224)) 
        img_array = np.array(img) / 255.0 
        img_array = np.expand_dims(img_array, axis=0) 
        
        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions)
        
        class_names = ['Angry', 'Happy', 'Relaxed', 'Sad'] 
        behavior = class_names[predicted_class_index]
        confidence = round(float(np.max(predictions) * 100), 1)

        new_prediction = Prediction(behavior=behavior, confidence=confidence, user_id=current_user.id)
        db.session.add(new_prediction)
        db.session.commit()

        return jsonify({'behavior': behavior, 'confidence': confidence})
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': 'Failed to process image'}), 500

# --- UPGRADED SMART CHATBOT ---
@app.route('/chatbot', methods=['POST'])
def chatbot():
    data = request.json
    msg = data.get('message', '').lower()
    
    # Define the knowledge base. 
    # If ANY of the keywords are found in the message, it returns the response.
    # The list is ordered by priority (most specific first).
    rules = [
        # Greetings
        (['hi', 'hello', 'hey', 'hola', 'greetings'], 
         "Hi there! I'm FurSense Bot. 🐾 You can ask me about why your dog is stressed, not eating, acting aggressive, or dealing with trauma."),
        
        # Not Eating / Appetite
        (['not eating', 'won\'t eat', 'refuse food', 'hungry', 'appetite', 'starving', 'no food'], 
         "Loss of appetite can be caused by stress, dental pain, or gastrointestinal issues. Try warming their food or adding a little wet food. If they refuse food for more than 24 hours, please see a vet immediately."),

        # Trauma / Family / Stress
        (['stress', 'trauma', 'family', 'fight', 'yelling', 'abuse', 'anxious', 'anxiety', 'scared', 'fear'], 
         "Pets are highly sensitive to family trauma, loud noises, and changes in the home. Provide a quiet, safe space (like a crate with a blanket), keep their routine stable, and give them extra affection. Don't force them to interact if they hide."),

        # Travel / Cars
        (['travel', 'car', 'flight', 'trip', 'moving', 'move', 'vacation', 'airplane'], 
         "Travel anxiety is very common. Try using calming pheromone sprays, a secure crate, and take short practice drives beforehand. For long trips or flights, consult your vet about anti-nausea or anti-anxiety medication."),

        # Loss / Death of a mate
        (['loss', 'mate', 'died', 'death', 'passed away', 'grieving', 'grief', 'gone'], 
         "Pets grieve just like humans. They may whine, search for their mate, or lose appetite. Give them time, maintain their daily routine, and offer extra comfort. If they stop eating entirely for days, consult a vet for support."),

        # Illness / Sickness
        (['illness', 'sick', 'vomit', 'diarrhea', 'fever', 'lethargic', 'tired', 'weak', 'shaking', 'poison'], 
         "Vomiting, lethargy, diarrhea, or shaking are signs of illness or poisoning. Ensure they have fresh water and contact your vet or an emergency animal hospital immediately."),

        # Aggression / Biting
        (['aggressive', 'bite', 'biting', 'growl', 'snarl', 'attack', 'mean'], 
         "Aggression is often fear-based or due to pain. Do not punish them. Give them space, avoid direct eye contact, and consult a professional dog behaviorist to safely address the trigger."),

        # Allergies / Itching
        (['itch', 'scratch', 'allergy', 'rash', 'skin', 'fleas', 'biting themselves'], 
         "Constant scratching or biting their skin could be allergies, fleas, or a skin infection. Check for fleas and consult your vet for proper allergy medication or a specialized shampoo."),

        # Relaxed / Calm
        (['relaxed', 'calm', 'chill', 'happy', 'sleeping', 'content'], 
         "That's wonderful! A relaxed pet is a happy pet. Keep up their routine, give them plenty of love, and maintain a calm environment. 🌟"),

        # Poop / Pee issues
        (['poop', 'pee', 'potty', 'accident', 'house training', 'peeing'], 
         "Sudden accidents in the house can be a sign of a urinary tract infection, stress, or a territory issue. If they are straining to pee, see a vet immediately as it can be an emergency."),

        # Vet / Emergency
        (['vet', 'doctor', 'emergency', 'hospital', 'help'], 
         "If you suspect a medical emergency (like eating chocolate, grapes, or severe lethargy), please contact your local emergency vet immediately. Do not wait.")
    ]

    # Default response
    response = "I'm not sure about that specific symptom. As an AI, I can't diagnose medical conditions. Please consult a veterinarian for professional advice. 🩺"

    # Loop through rules and check if any keyword is in the user's message
    for keywords, reply in rules:
        if any(keyword in msg for keyword in keywords):
            response = reply
            break # Stop checking once we find the best match

    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)