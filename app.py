from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import pickle
import pandas as pd
import numpy as np
import re
from scipy.sparse import hstack

app = Flask(__name__)
app.secret_key = "smartcart_2026_mca"

# --- 1. SQLite Database Setup ---
def init_db():
    conn = sqlite3.connect('users.db')
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        password TEXT
    )''')
    conn.commit()
    conn.close()

# Helper to get DB connection
def get_db_connection():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row # Allows accessing columns by name
    return conn

# --- 2. Load ML Models ---
try:
    df = pickle.load(open('smartcart_data.pkl', 'rb'))
    model = pickle.load(open('smartcart_model.pkl', 'rb'))
    tfidf = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
    print("✅ ML Models loaded successfully!")
except Exception as e:
    print(f"❌ ML Loading Error: {e}")

# --- 3. Routes ---

@app.route('/')
def home():
    top_products = df.sort_values(by='engagement_score', ascending=False).head(12)
    return render_template('index.html', products=top_products.to_dict('records'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')

        if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            flash("Invalid email format", "danger")
            return redirect(url_for('signup'))

        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (name, email, password) VALUES (?, ?, ?)", (name, email, password))
            conn.commit()
            conn.close()
            session['user'] = name
            return redirect(url_for('home'))
        except sqlite3.IntegrityError:
            flash("Email already exists!", "danger")
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        conn = get_db_connection()
        cursor = conn.cursor()
        user = cursor.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password)).fetchone()
        conn.close()

        if user:
            session['user'] = user['name']
            return redirect(url_for('home'))
        else:
            flash("Invalid credentials", "danger")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('home'))

@app.route('/recommend', methods=['POST'])
def recommend():
    user_input = request.form.get('user_input')
    query_vec = tfidf.transform([user_input])
    dummy_features = np.zeros((1, 3)) 
    combined_query = hstack([query_vec, dummy_features])
    distances, indices = model.kneighbors(combined_query)
    results = df.iloc[indices.flatten()].to_dict('records')
    return render_template('index.html', products=results, query=user_input)

@app.route('/checkout', methods=['GET', 'POST'])
def checkout():
    if request.method == 'POST':
        # Here you would typically save the address to the DB
        flash("Order placed successfully!", "success")
        return redirect(url_for('home'))
    return render_template('checkout.html')

if __name__ == "__main__":
    init_db() # Create the database file if it doesn't exist
    app.run(debug=True)