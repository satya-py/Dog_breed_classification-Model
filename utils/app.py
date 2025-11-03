import os
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import tensorflow as tf
from PIL import Image
import numpy as np
from datetime import datetime

# Import breed info
from breed_info import BREED_INFO, DEFAULT_INFO

# Get the base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Initialize Flask app with correct template folder
app = Flask(__name__, 
            template_folder=os.path.join(BASE_DIR, 'templates', 'auth'),
            static_folder=os.path.join(BASE_DIR, 'static'))

# Configuration
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(BASE_DIR, "uploads", "dog_app.sqlite")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads', 'dog_breed_images')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'uploads'), exist_ok=True)

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Load model and breed classes
try:
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'dog_breed_model.h5')
    CLASSES_PATH = os.path.join(BASE_DIR, 'models', 'breed_classes.npy')
    
    model = tf.keras.models.load_model(MODEL_PATH)
    breed_classes = np.load(CLASSES_PATH, allow_pickle=True)
    print("✓ Model and breed classes loaded successfully!")
except Exception as e:
    print(f"⚠ Model loading error: {e}")
    model = None
    breed_classes = list(BREED_INFO.keys())

# ============== DATABASE MODELS ==============
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    breed = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    image_filename = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Dog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    breed = db.Column(db.String(100), nullable=False)
    age = db.Column(db.String(50), nullable=False)
    gender = db.Column(db.String(20), nullable=False)
    location = db.Column(db.String(100), default="Unknown")
    image = db.Column(db.String(200), nullable=False)
    adopt = db.Column(db.Boolean, default=True)
    price = db.Column(db.Integer, nullable=True)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ============== HELPER FUNCTIONS ==============
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}

def predict_breed(image_path):
    """Predict dog breed from image"""
    if model is None:
        # Return dummy prediction if model not loaded
        return "Golden Retriever", 95.5, [
            ("Golden Retriever", 95.5),
            ("Labrador Retriever", 3.2),
            ("German Shepherd", 0.8),
            ("Beagle", 0.3),
            ("Poodle", 0.2)
        ]
    
    try:
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = model.predict(img_array)
        top5_indices = np.argsort(predictions[0])[-5:][::-1]
        
        breed = breed_classes[top5_indices[0]]
        confidence = float(predictions[0][top5_indices[0]] * 100)
        
        top5 = [(breed_classes[i], float(predictions[0][i] * 100)) 
                for i in top5_indices]
        
        return breed, confidence, top5
    except Exception as e:
        print(f"Prediction error: {e}")
        return "Unknown", 0.0, []

# ============== ROUTES ==============
@app.route('/')
def home():
    featured = Dog.query.limit(3).all()
    return render_template('home.html', featured=featured)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/detector')
@app.route('/detector_public')
def detector_public():
    return render_template('detector.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/adopt')
def adopt():
    # Get filter parameters
    breed_filter = request.args.get('breed', '')
    age_filter = request.args.get('age', '')
    gender_filter = request.args.get('gender', '')
    
    # Query dogs
    query = Dog.query
    if breed_filter:
        query = query.filter_by(breed=breed_filter)
    if age_filter:
        query = query.filter_by(age=age_filter)
    if gender_filter:
        query = query.filter_by(gender=gender_filter)
    
    dogs = query.all()
    
    # Get unique values for filters
    breeds = db.session.query(Dog.breed).distinct().all()
    breeds = [b[0] for b in breeds]
    ages = ["Puppy", "Young", "Adult", "Senior"]
    genders = ["Male", "Female"]
    
    return render_template('adopt.html', 
                         dogs=dogs, 
                         breeds=breeds, 
                         ages=ages, 
                         genders=genders)

@app.route('/dog/<int:dog_id>')
def dog_detail(dog_id):
    dog = Dog.query.get_or_404(dog_id)
    
    # Get breed info
    info = BREED_INFO.get(dog.breed, DEFAULT_INFO)
    
    # Sample traits
    traits = ["Friendly", "Active", "Family-friendly"]
    
    # Multiple images (for carousel)
    dog.images = [dog.image] * 3  # Duplicate for demo
    
    return render_template('dog_detail.html', 
                         dog=dog, 
                         info=info, 
                         traits=traits)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        flash('No file uploaded', 'danger')
        return redirect(url_for('detector_public'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'danger')
        return redirect(url_for('detector_public'))
    
    if file and allowed_file(file.filename):
        try:
            # Save file
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Predict
            breed, confidence, top5 = predict_breed(filepath)
            
            # Save to database
            prediction = Prediction(
                user_id=current_user.id if current_user.is_authenticated else None,
                breed=breed,
                confidence=confidence,
                image_filename=filename
            )
            db.session.add(prediction)
            db.session.commit()
            
            # Get breed info
            info = BREED_INFO.get(breed, DEFAULT_INFO)
            
            # Render result
            image_path = url_for('static', filename=f'../uploads/dog_breed_images/{filename}')
            return render_template('result.html',
                                 prediction=prediction,
                                 image_path=image_path,
                                 top5=top5,
                                 info=info)
        
        except Exception as e:
            flash(f'Error processing image: {str(e)}', 'danger')
            return redirect(url_for('detector_public'))
    
    flash('Invalid file type. Please upload JPG or PNG.', 'danger')
    return redirect(url_for('detector_public'))

@app.route('/history')
@login_required
def history():
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.created_at.desc()).all()
    return render_template('history.html', predictions=predictions)

@app.route('/result/<int:prediction_id>')
def result_by_id(prediction_id):
    prediction = Prediction.query.get_or_404(prediction_id)
    info = BREED_INFO.get(prediction.breed, DEFAULT_INFO)
    image_path = url_for('static', filename=f'../uploads/dog_breed_images/{prediction.image_filename}')
    
    # Reconstruct top5 (simplified)
    top5 = [(prediction.breed, prediction.confidence)]
    
    return render_template('result.html',
                         prediction=prediction,
                         image_path=image_path,
                         top5=top5,
                         info=info)

# ============== AUTHENTICATION ==============
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            flash('Login successful!', 'success')
            next_page = request.args.get('next')
            return redirect(next_page or url_for('home'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'danger')
        elif User.query.filter_by(email=email).first():
            flash('Email already registered', 'danger')
        else:
            user = User(username=username, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully', 'info')
    return redirect(url_for('home'))

# ============== API ROUTES ==============
@app.route('/api/breed/<breed_name>')
def get_breed_info(breed_name):
    breed_data = BREED_INFO.get(breed_name)
    if breed_data:
        return jsonify(breed_data)
    return jsonify({'error': 'Breed not found'}), 404

# ============== INITIALIZE DATABASE ==============
def init_db():
    with app.app_context():
        db.create_all()
        
        # Add sample dogs if none exist
        if Dog.query.count() == 0:
            sample_dogs = [
                Dog(breed="Golden Retriever", age="Adult", gender="Male", 
                    image="https://images.unsplash.com/photo-1633722715463-d30f4f325e24?w=400", 
                    adopt=True, location="New Delhi"),
                Dog(breed="Labrador Retriever", age="Puppy", gender="Female", 
                    image="https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=400", 
                    adopt=False, price=15000, location="Mumbai"),
                Dog(breed="German Shepherd", age="Young", gender="Male", 
                    image="https://images.unsplash.com/photo-1568572933382-74d440642117?w=400", 
                    adopt=True, location="Bangalore"),
            ]
            db.session.add_all(sample_dogs)
            db.session.commit()
            print("✓ Sample dogs added to database")

# ============== RUN APPLICATION ==============
if __name__ == '__main__':
    print(f"\n{'='*60}")
    print(f"🐶 Dog Breed Classification System")
    print(f"{'='*60}")
    print(f"Template folder: {app.template_folder}")
    print(f"Static folder: {app.static_folder}")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Templates exist: {os.path.exists(app.template_folder)}")
    print(f"{'='*60}\n")
    
    init_db()
    
    print("🚀 Starting Flask development server...")
    print("📍 Visit: http://127.0.0.1:5000")
    print("⚠️  Press CTRL+C to quit\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)