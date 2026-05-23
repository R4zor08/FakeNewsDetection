import flet as ft
from flet import Icons
import hashlib
import sqlite3
import os
import re
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
import threading
import time
from urllib.parse import urlparse
import json
import io
import base64
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import csv
import zipfile
import tempfile
import matplotlib.pyplot as plt
from reportlab.lib.units import inch

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import joblib

from newsapi import NewsApiClient

try:
    import kaggle
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    print("Kaggle module not found. Some features will be limited. Install with: pip install kaggle")

class DatabaseManager:
    def __init__(self, db_path="ultimate_fake_news_app.db"):
        self.db_path = db_path
        self.init_database()
    
    def get_connection(self):
        max_retries = 3
        retry_delay = 1
        
        for attempt in range(max_retries):
            try:
                conn = sqlite3.connect(self.db_path, timeout=30.0)
                conn.execute("PRAGMA journal_mode=WAL")  
                conn.execute("PRAGMA busy_timeout=30000")  
                return conn
            except sqlite3.Error as e:
                if attempt < max_retries - 1:
                    print(f"Database connection attempt {attempt + 1} failed: {str(e)}")
                    time.sleep(retry_delay)
                else:
                    print(f"Database connection failed after {max_retries} attempts: {str(e)}")
                    raise
    
    def init_database(self):
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
            if not cursor.fetchone():
                cursor.execute('''
                    CREATE TABLE users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT UNIQUE NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT DEFAULT 'user',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        last_login TIMESTAMP,
                        theme_preference TEXT DEFAULT 'light',
                        is_active BOOLEAN DEFAULT 1
                    )
                ''')
            
                admin_password = hashlib.sha256("admin123".encode()).hexdigest()
                cursor.execute(
                    "INSERT INTO users (username, email, password_hash, role) VALUES (?, ?, ?, ?)",
                    ("admin", "admin@fakenews.com", admin_password, "admin")
                )
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='analysis_history'")
            if not cursor.fetchone():
                cursor.execute('''
                    CREATE TABLE analysis_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER,
                        text_content TEXT NOT NULL,
                        prediction_score REAL,
                        prediction_label TEXT,
                        model_used TEXT,
                        source_url TEXT,
                        source_credibility REAL,
                        confidence_score REAL,
                        analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id)
                    )
                ''')
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='news_sources'")
            if not cursor.fetchone():
                cursor.execute('''
                    CREATE TABLE news_sources (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        domain TEXT UNIQUE NOT NULL,
                        credibility_score REAL DEFAULT 50.0,
                        bias_rating TEXT DEFAULT 'unknown',
                        verification_count INTEGER DEFAULT 0,
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='news_feeds'")
            if not cursor.fetchone():
                cursor.execute('''
                    CREATE TABLE news_feeds (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL,
                        description TEXT,
                        url TEXT UNIQUE NOT NULL,
                        source TEXT,
                        published_at TIMESTAMP,
                        credibility_score REAL,
                        analysis_status TEXT DEFAULT 'pending',
                        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='system_logs'")
            if not cursor.fetchone():
                cursor.execute('''
                    CREATE TABLE system_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER,
                        action TEXT NOT NULL,
                        details TEXT,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id)
                    )
                ''')
            
            conn.commit()
        finally:
            conn.close()
    
    def create_user(self, username, email, password_hash, role="user"):
        max_retries = 3
        retry_delay = 1
        
        for attempt in range(max_retries):
            conn = None
            try:
                conn = self.get_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO users (username, email, password_hash, role) VALUES (?, ?, ?, ?)",
                    (username, email, password_hash, role)
                )
                conn.commit()
                user_id = cursor.lastrowid
                return True, user_id
            except sqlite3.IntegrityError:
                return False, None
            except sqlite3.Error as e:
                if attempt < max_retries - 1:
                    print(f"Database operation attempt {attempt + 1} failed: {str(e)}")
                    time.sleep(retry_delay)
                else:
                    print(f"Database operation failed after {max_retries} attempts: {str(e)}")
                    return False, None
            finally:
                if conn:
                    conn.close()
    
    def authenticate_user(self, username, password_hash):
        max_retries = 3
        retry_delay = 1 
        
        for attempt in range(max_retries):
            conn = None
            try:
                conn = self.get_connection()
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, role, theme_preference, is_active FROM users WHERE username = ? AND password_hash = ?",
                    (username, password_hash)
                )
                result = cursor.fetchone()
                
                if result and result[3]:
                    cursor.execute(
                        "UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?",
                        (result[0],)
                    )
                    conn.commit()
                
                return result
            except sqlite3.Error as e:
                if attempt < max_retries - 1:
                    print(f"Database operation attempt {attempt + 1} failed: {str(e)}")
                    time.sleep(retry_delay)
                else:
                    print(f"Database operation failed after {max_retries} attempts: {str(e)}")
                    return None
            finally:
                if conn:
                    conn.close()
    
    def update_theme_preference(self, user_id, theme):
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE users SET theme_preference = ? WHERE id = ?",
                (theme, user_id)
            )
            conn.commit()
        finally:
            conn.close()
    
    def get_user_history(self, user_id, limit=20):
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT text_content, prediction_score, prediction_label, 
                       source_url, source_credibility, analyzed_at
                FROM analysis_history 
                WHERE user_id = ?
                ORDER BY analyzed_at DESC
                LIMIT ?
            """, (user_id, limit))
            return cursor.fetchall()
        finally:
            conn.close()
    
    def save_analysis(self, user_id, text_content, prediction_score, prediction_label, source_url=None, source_credibility=None):
        """Save analysis result to database"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO analysis_history 
                (user_id, text_content, prediction_score, prediction_label, source_url, source_credibility)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (user_id, text_content, prediction_score, prediction_label, source_url, source_credibility))
            conn.commit()
        finally:
            conn.close()
    
    def get_all_users(self):
        """Get all users from database"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, username, email, role, created_at, last_login, is_active 
                FROM users 
                ORDER BY created_at DESC
            """)
            return cursor.fetchall()
        finally:
            conn.close()
    
    def update_user_status(self, user_id, is_active):
        """Update user's active status"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE users SET is_active = ? WHERE id = ?",
                (is_active, user_id)
            )
            conn.commit()
        finally:
            conn.close()
    
    def log_action(self, user_id, action, details=""):
        """Log user action to system logs"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO system_logs (user_id, action, details) VALUES (?, ?, ?)",
                (user_id, action, details)
            )
            conn.commit()
        finally:
            conn.close()
    
    def get_system_stats(self):
        """Get system statistics"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            
            # Get user count
            cursor.execute("SELECT COUNT(*) FROM users WHERE is_active = 1")
            active_users = cursor.fetchone()[0]
            
            # Get analysis count
            cursor.execute("SELECT COUNT(*) FROM analysis_history")
            total_analyses = cursor.fetchone()[0]
            
            # Get recent activity
            cursor.execute("""
                SELECT COUNT(*) FROM analysis_history 
                WHERE analyzed_at > datetime('now', '-24 hours')
            """)
            recent_analyses = cursor.fetchone()[0]
            
            return {
                'active_users': active_users,
                'total_analyses': total_analyses,
                'recent_analyses': recent_analyses
            }
        finally:
            conn.close()
    
    def get_user_profile(self, user_id):
        """Get user profile information"""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT username, email, role, created_at, last_login
                FROM users 
                WHERE id = ?
            """, (user_id,))
            return cursor.fetchone()
        finally:
            conn.close()

# Kaggle Dataset Manager
class KaggleDatasetManager:
    def __init__(self):
        self.dataset_path = "fake_news_dataset.csv"
        self.is_downloaded = False
    
    def setup_kaggle_credentials(self, username, key):
        """Setup Kaggle API credentials"""
        if not KAGGLE_AVAILABLE:
            return False, "Kaggle module not installed. Please install with: pip install kaggle"
            
        try:
            kaggle_dir = os.path.expanduser("~/.kaggle")
            os.makedirs(kaggle_dir, exist_ok=True)
            
            credentials = {
                "username": username,
                "key": key
            }
            
            with open(os.path.join(kaggle_dir, "kaggle.json"), "w") as f:
                json.dump(credentials, f)
            
            os.chmod(os.path.join(kaggle_dir, "kaggle.json"), 0o600)
            return True, "Kaggle credentials configured successfully"
        except Exception as e:
            return False, f"Error setting up credentials: {str(e)}"
    
    def download_dataset(self, progress_callback=None):
        """Download fake news dataset from Kaggle"""
        try:
            if progress_callback:
                progress_callback(10, "Preparing dataset...")
            
            # If Kaggle is not available, create sample dataset
            if not KAGGLE_AVAILABLE:
                if progress_callback:
                    progress_callback(30, "Creating sample dataset...")
                return True, self.create_sample_dataset()
            
            # Try to download the dataset
            try:
                kaggle.api.dataset_download_files(
                    'clmentbisaillon/fake-and-real-news-dataset',
                    path='.',
                    unzip=True
                )
                if progress_callback:
                    progress_callback(50, "Dataset downloaded, processing...")
            except Exception as e:
                # If Kaggle API fails, create a comprehensive sample dataset
                if progress_callback:
                    progress_callback(30, "Creating sample dataset...")
                return True, self.create_sample_dataset()
            
            # Load and process the dataset
            if progress_callback:
                progress_callback(70, "Loading dataset...")
            
            # Try to load real dataset files
            fake_file = "Fake.csv"
            true_file = "True.csv"
            
            if os.path.exists(fake_file) and os.path.exists(true_file):
                fake_df = pd.read_csv(fake_file)
                true_df = pd.read_csv(true_file)
                
                # Add labels
                fake_df['label'] = 1
                true_df['label'] = 0
                
                # Combine datasets
                df = pd.concat([fake_df, true_df], ignore_index=True)
                
                # Use 'text' column if available, otherwise combine title and text
                if 'text' in df.columns:
                    df['content'] = df['text']
                else:
                    df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
                
            else:
                # Use sample dataset
                df = pd.read_csv(self.dataset_path)
            
            if progress_callback:
                progress_callback(90, "Preprocessing data...")
            
            # Clean and preprocess
            df = df.dropna(subset=['content'])
            df['content'] = df['content'].astype(str)
            
            # Save processed dataset
            df[['content', 'label']].to_csv(self.dataset_path, index=False)
            
            if progress_callback:
                progress_callback(100, f"Dataset ready! {len(df)} articles loaded.")
            
            self.is_downloaded = True
            return True, df
            
        except Exception as e:
            if progress_callback:
                progress_callback(0, f"Error: {str(e)}")
            return False, None
    
    def create_sample_dataset(self):
        """Create a comprehensive sample dataset"""
        fake_news_samples = [
            "BREAKING: Scientists discover shocking truth about vaccines that doctors don't want you to know! This will change everything!",
            "EXCLUSIVE: Celebrity spotted doing normal human activities, you won't believe what happens next! Click here for shocking details!",
            "LEAKED: Government documents reveal secret plan to control your mind through 5G towers and chemtrails!",
            "UNBELIEVABLE: This one weird trick will make you rich overnight, banks hate it! Doctors are amazed!",
            "EXPOSED: The truth about organic food that the industry doesn't want you to know! Big pharma conspiracy revealed!",
            "SHOCKING: Local man discovers ancient secret that makes him immortal! Scientists baffled by this discovery!",
            "URGENT: New study proves that drinking water is actually dangerous! What they don't tell you will shock you!",
            "BREAKING: Aliens have been living among us for decades, government finally admits the truth!",
            "EXCLUSIVE: This miracle cure will eliminate all diseases forever! Pharmaceutical companies trying to hide it!",
            "LEAKED: Secret footage shows politicians planning to steal your money through fake climate change agenda!"
        ]
        
        real_news_samples = [
            "The Federal Reserve announced new interest rate policies to combat inflation, raising rates by 0.25 percentage points.",
            "Local university researchers publish peer-reviewed study on climate change impacts in coastal regions.",
            "Stock market closes with mixed results as investors await quarterly earnings reports from major corporations.",
            "New archaeological discovery sheds light on ancient civilization practices in Mediterranean region.",
            "Medical journal publishes comprehensive study on COVID-19 vaccine effectiveness across different age groups.",
            "Economic indicators show steady growth in manufacturing sector, unemployment rates remain stable.",
            "Research team at MIT develops new renewable energy technology that could reduce solar panel costs.",
            "Local government announces infrastructure improvement plans for public transportation system.",
            "International trade negotiations continue as countries work to establish new economic partnerships.",
            "Health officials provide update on seasonal flu vaccination campaign, recommend early immunization."
        ]
        
        # Create expanded dataset
        all_texts = []
        all_labels = []
        
        # Add fake news samples (multiple variations)
        for text in fake_news_samples:
            for i in range(5):  # Create 5 variations of each
                variation = text.replace("BREAKING:", ["URGENT:", "ALERT:", "SHOCKING:", "EXCLUSIVE:", "LEAKED:"][i % 5])
                all_texts.append(variation)
                all_labels.append(1)
        
        # Add real news samples (multiple variations)
        for text in real_news_samples:
            for i in range(5):  # Create 5 variations of each
                all_texts.append(text)
                all_labels.append(0)
        
        # Create DataFrame
        df = pd.DataFrame({
            'content': all_texts,
            'label': all_labels
        })
        
        # Shuffle the dataset
        df = df.sample(frac=1).reset_index(drop=True)
        
        # Save to CSV
        df.to_csv(self.dataset_path, index=False)
        return df

# Advanced ML Model Manager
class AdvancedMLManager:
    def __init__(self):
        self.models = {}
        self.vectorizers = {}
        self.is_trained = False
        self.model_performances = {}
        self.best_model = None
        self.model_dir = "models"
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Define model configurations
        self.model_configs = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'name': 'Logistic Regression'
            },
            'random_forest': {
                'model': RandomForestClassifier(n_estimators=100, random_state=42),
                'name': 'Random Forest'
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'name': 'Gradient Boosting'
            },
            'svm': {
                'model': SVC(probability=True, random_state=42),
                'name': 'Support Vector Machine'
            },
            'naive_bayes': {
                'model': MultinomialNB(),
                'name': 'Naive Bayes'
            }
        }
    
    def train_models(self, df, progress_callback=None):
        """Train multiple ML models and compare performance"""
        try:
            if progress_callback:
                progress_callback(10, "Preparing data...")
            
            # Prepare data
            X = df['content']
            y = df['label']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            total_models = len(self.model_configs)
            
            for i, (model_name, config) in enumerate(self.model_configs.items()):
                if progress_callback:
                    progress = 20 + (i * 60 // total_models)
                    progress_callback(progress, f"Training {config['name']}...")
                
                # Create pipeline with TF-IDF vectorizer
                pipeline = Pipeline([
                    ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english', lowercase=True)),
                    ('classifier', config['model'])
                ])
                
                # Train model
                pipeline.fit(X_train, y_train)
                
                # Evaluate model
                y_pred = pipeline.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                
                # Cross-validation score
                cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
                
                # Store model and performance
                self.models[model_name] = pipeline
                self.model_performances[model_name] = {
                    'accuracy': accuracy,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'name': config['name']
                }
                
                # Save model
                model_path = os.path.join(self.model_dir, f"{model_name}.pkl")
                joblib.dump(pipeline, model_path)
            
            # Find best model
            best_model_name = max(self.model_performances.keys(), 
                                key=lambda x: self.model_performances[x]['accuracy'])
            self.best_model = best_model_name
            
            if progress_callback:
                progress_callback(90, "Finalizing models...")
            
            self.is_trained = True
            
            if progress_callback:
                best_acc = self.model_performances[best_model_name]['accuracy']
                progress_callback(100, f"Training complete! Best model: {self.model_performances[best_model_name]['name']} ({best_acc:.2%})")
            
            return True
            
        except Exception as e:
            if progress_callback:
                progress_callback(0, f"Training failed: {str(e)}")
            return False
    
    def load_models(self):
        """Load pre-trained models"""
        try:
            for model_name in self.model_configs.keys():
                model_path = os.path.join(self.model_dir, f"{model_name}.pkl")
                if os.path.exists(model_path):
                    self.models[model_name] = joblib.load(model_path)
            
            if self.models:
                self.is_trained = True
                self.best_model = list(self.models.keys())[0]  # Default to first model
                return True
        except:
            pass
        return False
    
    def predict(self, text, model_name=None):
        """Predict using specified model or best model"""
        if not self.is_trained:
            return 50, "Models not trained", 0.5
        
        if model_name is None:
            model_name = self.best_model
        
        if model_name not in self.models:
            model_name = list(self.models.keys())[0]
        
        try:
            model = self.models[model_name]
            
            # Get prediction probabilities
            prob = model.predict_proba([text])[0]
            real_prob = prob[0] * 100  # Probability of being real
            fake_prob = prob[1] * 100  # Probability of being fake
            
            # Confidence score (how certain the model is)
            confidence = max(prob) - min(prob)
            
            if real_prob > 70:
                verdict = "Likely Real News"
            elif real_prob > 40:
                verdict = "Uncertain - Needs Verification"
            else:
                verdict = "Likely Fake News"
            
            return real_prob, verdict, confidence
            
        except Exception as e:
            return 50, f"Prediction error: {str(e)}", 0.5

# News Feed Manager
class NewsFeedManager:
    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.news_api_key = None  # Set this with a real News API key
        self.news_client = None
    
    def setup_news_api(self, api_key):
        """Setup News API client"""
        try:
            self.news_api_key = api_key
            self.news_client = NewsApiClient(api_key=api_key)
            return True, "News API configured successfully"
        except Exception as e:
            return False, f"Error setting up News API: {str(e)}"
    
    def fetch_latest_news(self, progress_callback=None):
        """Fetch latest news from various sources"""
        try:
            if progress_callback:
                progress_callback(10, "Fetching latest news...")
            
            # Try to use News API if configured
            if self.news_client:
                try:
                    news = self.news_client.get_top_headlines(
                        language='en',
                        page_size=20
                    )
                    
                    if news and news.get('articles'):
                        articles = news['articles']
                        if progress_callback:
                            progress_callback(50, "Processing news articles...")
                        
                        # Store news in database
                        conn = sqlite3.connect(self.db_manager.db_path)
                        cursor = conn.cursor()
                        
                        for i, article in enumerate(articles):
                            if progress_callback:
                                progress = 50 + (i * 40 // len(articles))
                                progress_callback(progress, f"Processing article {i+1}/{len(articles)}")
                            
                            try:
                                cursor.execute("""
                                    INSERT OR REPLACE INTO news_feeds 
                                    (title, description, url, source, published_at, analysis_status)
                                    VALUES (?, ?, ?, ?, ?, ?)
                                """, (
                                    article['title'],
                                    article['description'],
                                    article['url'],
                                    article['source']['name'],
                                    article['publishedAt'],
                                    'pending'
                                ))
                            except sqlite3.IntegrityError:
                                pass  # Article already exists
                            except Exception as e:
                                print(f"Error processing article: {str(e)}")
                        
                        conn.commit()
                        conn.close()
                        
                        if progress_callback:
                            progress_callback(100, f"Fetched {len(articles)} news articles")
                        
                        return True, len(articles)
                
                except Exception as e:
                    print(f"News API error: {str(e)}")
                    # Fall back to sample data
            
            # Fallback to sample news data
            if progress_callback:
                progress_callback(30, "Using sample news data...")
            
            sample_news = [
                {
                    'title': 'Breaking: Major Economic Policy Changes Announced',
                    'description': 'Government officials announce significant changes to economic policy affecting multiple sectors.',
                    'url': 'https://example-news.com/economic-policy',
                    'source': 'Economic Times',
                    'published_at': datetime.now() - timedelta(hours=2)
                },
                {
                    'title': 'SHOCKING: Miracle Cure Discovered by Local Doctor!',
                    'description': 'You won\'t believe what this doctor discovered that pharmaceutical companies don\'t want you to know!',
                    'url': 'https://fake-news-site.com/miracle-cure',
                    'source': 'Health Secrets Daily',
                    'published_at': datetime.now() - timedelta(hours=1)
                },
                {
                    'title': 'Scientific Research Reveals New Climate Data',
                    'description': 'Peer-reviewed study published in Nature journal shows new insights into climate change patterns.',
                    'url': 'https://science-journal.com/climate-study',
                    'source': 'Science Daily',
                    'published_at': datetime.now() - timedelta(minutes=30)
                }
            ]
            
            if progress_callback:
                progress_callback(50, "Processing sample articles...")
            
            # Store news in database
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            
            for i, article in enumerate(sample_news):
                if progress_callback:
                    progress = 50 + (i * 40 // len(sample_news))
                    progress_callback(progress, f"Processing article {i+1}/{len(sample_news)}")
                
                try:
                    cursor.execute("""
                        INSERT OR REPLACE INTO news_feeds 
                        (title, description, url, source, published_at, analysis_status)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """, (
                        article['title'],
                        article['description'],
                        article['url'],
                        article['source'],
                        article['published_at'],
                        'pending'
                    ))
                except sqlite3.IntegrityError:
                    pass  # Article already exists
                except Exception as e:
                    print(f"Error processing sample article: {str(e)}")
            
            conn.commit()
            conn.close()
            
            if progress_callback:
                progress_callback(100, f"Fetched {len(sample_news)} sample articles")
            
            return True, len(sample_news)
            
        except Exception as e:
            if progress_callback:
                progress_callback(0, f"Error fetching news: {str(e)}")
            return False, 0
    
    def get_recent_news(self, limit=10):
        """Get recent news from database"""
        try:
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT title, description, url, source, published_at, credibility_score, analysis_status
                FROM news_feeds 
                ORDER BY published_at DESC 
                LIMIT ?
            """, (limit,))
            results = cursor.fetchall()
            conn.close()
            return results
        except Exception as e:
            print(f"Error getting recent news: {str(e)}")
            return []

# Export Manager
class ExportManager:
    def __init__(self, db_manager):
        self.db_manager = db_manager
    
    def export_analysis_history_pdf(self, user_id, filename=None):
        """Export user's analysis history to PDF with charts and comprehensive analysis"""
        try:
            if filename is None:
                filename = f"analysis_history_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            
            # Get user's analysis history
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT ah.text_content, ah.prediction_score, ah.prediction_label, 
                       ah.model_used, ah.source_url, ah.source_credibility, 
                       ah.analyzed_at, u.username
                FROM analysis_history ah
                JOIN users u ON ah.user_id = u.id
                WHERE ah.user_id = ?
                ORDER BY ah.analyzed_at DESC
            """, (user_id,))
            
            history_data = cursor.fetchall()
            conn.close()
            
            if not history_data:
                return False, "No analysis history found"
            
            # Create PDF
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
            styles = getSampleStyleSheet()
            
            # Custom styles
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                spaceAfter=30,
                alignment=1  # Center alignment
            )
            
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading2'],
                fontSize=16,
                spaceAfter=12,
                textColor=colors.HexColor('#2C3E50')
            )
            
            normal_style = ParagraphStyle(
                'CustomNormal',
                parent=styles['Normal'],
                fontSize=10,
                spaceAfter=8,
                textColor=colors.HexColor('#34495E')
            )
            
            story = []
            
            # Title and Header
            story.append(Paragraph("Fake News Analysis Report", title_style))
            story.append(Spacer(1, 20))
            
            # User info and summary
            username = history_data[0][7]
            story.append(Paragraph(f"<b>User:</b> {username}", normal_style))
            story.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
            story.append(Paragraph(f"<b>Total Analyses:</b> {len(history_data)}", normal_style))
            story.append(Spacer(1, 20))
            
            # Summary Statistics
            story.append(Paragraph("Summary Statistics", heading_style))
            
            # Calculate statistics
            scores = [record[1] for record in history_data]
            avg_score = sum(scores) / len(scores)
            fake_count = sum(1 for record in history_data if record[2].lower() == 'fake')
            real_count = len(history_data) - fake_count
            
            # Create summary table
            summary_data = [
                ["Metric", "Value"],
                ["Average Credibility Score", f"{avg_score:.1f}%"],
                ["Total Analyses", str(len(history_data))],
                ["Fake News Detected", str(fake_count)],
                ["Real News Detected", str(real_count)],
                ["Fake News Percentage", f"{(fake_count/len(history_data)*100):.1f}%"]
            ]
            
            summary_table = Table(summary_data, colWidths=[200, 200])
            summary_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498DB')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ECF0F1')),
                ('TEXTCOLOR', (0, 1), (-1, -1), colors.HexColor('#2C3E50')),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 10),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ]))
            
            story.append(summary_table)
            story.append(Spacer(1, 20))
            
            # Detailed Analysis History
            story.append(Paragraph("Detailed Analysis History", heading_style))
            
            for i, record in enumerate(history_data):
                text_content, pred_score, pred_label, model_used, source_url, source_cred, analyzed_at, _ = record
                
                # Create a card-like section for each analysis
                analysis_data = [
                    [Paragraph(f"<b>Analysis #{i+1}</b>", normal_style), ""],
                    ["Date", analyzed_at],
                    ["Credibility Score", f"{pred_score:.1f}%"],
                    ["Verdict", pred_label],
                ]
                
                if model_used:
                    analysis_data.append(["Model Used", model_used])
                if source_url:
                    analysis_data.append(["Source URL", source_url])
                if source_cred:
                    analysis_data.append(["Source Credibility", f"{source_cred:.1f}%"])
                
                # Add text content
                display_text = text_content[:500] + "..." if len(text_content) > 500 else text_content
                analysis_data.append(["Text Analyzed", display_text])
                
                analysis_table = Table(analysis_data, colWidths=[120, 380])
                analysis_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498DB')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ECF0F1')),
                    ('TEXTCOLOR', (0, 1), (-1, -1), colors.HexColor('#2C3E50')),
                    ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                    ('FONTSIZE', (0, 1), (-1, -1), 10),
                    ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#BDC3C7')),
                    ('ALIGN', (0, 0), (0, -1), 'LEFT'),
                    ('ALIGN', (1, 0), (1, -1), 'LEFT'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('PADDING', (0, 0), (-1, -1), 6),
                ]))
                
                story.append(analysis_table)
                story.append(Spacer(1, 15))
            
            # Add footer with disclaimer
            story.append(Spacer(1, 20))
            disclaimer_style = ParagraphStyle(
                'Disclaimer',
                parent=styles['Normal'],
                fontSize=8,
                textColor=colors.HexColor('#7F8C8D'),
                alignment=1
            )
            story.append(Paragraph(
                "This report is generated automatically by the Fake News Detection System. " +
                "The analysis results are based on machine learning models and should be " +
                "used as a reference only. Always verify important information from reliable sources.",
                disclaimer_style
            ))
            
            doc.build(story)
            
            # Save to file
            with open(filename, 'wb') as f:
                f.write(buffer.getvalue())
            
            return True, filename
            
        except Exception as e:
            return False, f"Export failed: {str(e)}"
    
    def export_analysis_history_csv(self, user_id, filename=None):
        """Export user's analysis history to CSV with comprehensive data"""
        try:
            if filename is None:
                filename = f"analysis_history_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            
            # Get user's analysis history with additional details
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    ah.id,
                    ah.text_content,
                    ah.prediction_score,
                    ah.prediction_label,
                    ah.model_used,
                    ah.source_url,
                    ah.source_credibility,
                    ah.analyzed_at,
                    u.username,
                    u.email,
                    CASE 
                        WHEN ah.prediction_score >= 70 THEN 'High'
                        WHEN ah.prediction_score >= 40 THEN 'Medium'
                        ELSE 'Low'
                    END as confidence_level,
                    CASE 
                        WHEN ah.source_credibility >= 70 THEN 'High'
                        WHEN ah.source_credibility >= 40 THEN 'Medium'
                        ELSE 'Low'
                    END as source_reliability
                FROM analysis_history ah
                JOIN users u ON ah.user_id = u.id
                WHERE ah.user_id = ?
                ORDER BY ah.analyzed_at DESC
            """, (user_id,))
            
            history_data = cursor.fetchall()
            conn.close()
            
            if not history_data:
                return False, "No analysis history found"
            
            # Write CSV with comprehensive headers
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Write metadata header
                writer.writerow(['Fake News Analysis Export'])
                writer.writerow(['Generated:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
                writer.writerow(['User:', history_data[0][8]])  # username
                writer.writerow(['Email:', history_data[0][9]])  # email
                writer.writerow([])  # Empty row for separation
                
                # Write column headers
                writer.writerow([
                    'Analysis ID',
                    'Text Content',
                    'Credibility Score (%)',
                    'Verdict',
                    'Model Used',
                    'Source URL',
                    'Source Credibility (%)',
                    'Analysis Date',
                    'Confidence Level',
                    'Source Reliability'
                ])
                
                # Write data rows
                for record in history_data:
                    writer.writerow([
                        record[0],  # id
                        record[1],  # text_content
                        f"{record[2]:.1f}",  # prediction_score
                        record[3],  # prediction_label
                        record[4] or "Auto",  # model_used
                        record[5] or "",  # source_url
                        f"{record[6]:.1f}" if record[6] else "",  # source_credibility
                        record[7],  # analyzed_at
                        record[10],  # confidence_level
                        record[11] if record[6] else "N/A"  # source_reliability
                    ])
                
                # Write summary statistics
                writer.writerow([])  # Empty row for separation
                writer.writerow(['Summary Statistics'])
                
                # Calculate statistics
                scores = [float(record[2]) for record in history_data]
                avg_score = sum(scores) / len(scores)
                fake_count = sum(1 for record in history_data if record[3].lower() == 'fake')
                real_count = len(history_data) - fake_count
                
                writer.writerow(['Total Analyses:', len(history_data)])
                writer.writerow(['Average Credibility Score:', f"{avg_score:.1f}%"])
                writer.writerow(['Fake News Detected:', fake_count])
                writer.writerow(['Real News Detected:', real_count])
                writer.writerow(['Fake News Percentage:', f"{(fake_count/len(history_data)*100):.1f}%"])
            
            return True, filename
            
        except Exception as e:
            return False, f"Export failed: {str(e)}"
    
    def export_analysis_results(self, analysis_id, format='csv', progress_callback=None):
        """Export analysis results to specified format"""
        try:
            if progress_callback:
                progress_callback(10, "Preparing export...")
            
            # Get analysis results
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            
            try:
                cursor.execute("""
                    SELECT a.*, u.username, n.title as news_title, n.url as news_url
                    FROM analysis_history a
                    LEFT JOIN users u ON a.user_id = u.id
                    LEFT JOIN news_feeds n ON a.news_id = n.id
                    WHERE a.id = ?
                """, (analysis_id,))
                result = cursor.fetchone()
                
                if not result:
                    if progress_callback:
                        progress_callback(0, "Analysis not found")
                    return False, "Analysis not found"
                
                if progress_callback:
                    progress_callback(30, "Processing data...")
                
                # Create export directory if it doesn't exist
                export_dir = os.path.join(os.path.dirname(self.db_manager.db_path), 'exports')
                os.makedirs(export_dir, exist_ok=True)
                
                # Generate filename
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"analysis_{analysis_id}_{timestamp}"
                
                if format.lower() == 'csv':
                    filepath = os.path.join(export_dir, f"{filename}.csv")
                    if progress_callback:
                        progress_callback(50, "Writing CSV file...")
                    
                    with open(filepath, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            'Analysis ID', 'User', 'News Title', 'URL',
                            'Credibility Score', 'Analysis Date', 'Analysis Time',
                            'Keywords', 'Sentiment', 'Source Reliability'
                        ])
                        writer.writerow([
                            result[0],  # analysis_id
                            result[1],  # username
                            result[2],  # news_title
                            result[3],  # news_url
                            result[4],  # credibility_score
                            result[5],  # analyzed_at
                            result[6],  # analysis_time
                            result[7],  # keywords
                            result[8],  # sentiment
                            result[9]   # source_reliability
                        ])
                
                elif format.lower() == 'json':
                    filepath = os.path.join(export_dir, f"{filename}.json")
                    if progress_callback:
                        progress_callback(50, "Writing JSON file...")
                    
                    export_data = {
                        'analysis_id': result[0],
                        'user': result[1],
                        'news_title': result[2],
                        'url': result[3],
                        'credibility_score': result[4],
                        'analyzed_at': result[5],
                        'analysis_time': result[6],
                        'keywords': result[7],
                        'sentiment': result[8],
                        'source_reliability': result[9]
                    }
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(export_data, f, indent=4)
                
                else:
                    if progress_callback:
                        progress_callback(0, "Unsupported format")
                    return False, "Unsupported format"
                
                if progress_callback:
                    progress_callback(100, f"Export completed: {filepath}")
                
                return True, filepath
                
            except sqlite3.Error as e:
                if progress_callback:
                    progress_callback(0, f"Database error: {str(e)}")
                return False, f"Database error: {str(e)}"
            finally:
                conn.close()
                
        except Exception as e:
            if progress_callback:
                progress_callback(0, f"Export error: {str(e)}")
            return False, f"Export error: {str(e)}"
    
    def export_all_analyses(self, format='csv', progress_callback=None):
        """Export all analyses to specified format"""
        try:
            if progress_callback:
                progress_callback(10, "Preparing bulk export...")
            
            # Get all analyses
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            
            try:
                cursor.execute("""
                    SELECT a.*, u.username, n.title as news_title, n.url as news_url
                    FROM analysis_history a
                    LEFT JOIN users u ON a.user_id = u.id
                    LEFT JOIN news_feeds n ON a.news_id = n.id
                    ORDER BY a.analyzed_at DESC
                """)
                results = cursor.fetchall()
                
                if not results:
                    if progress_callback:
                        progress_callback(0, "No analyses found")
                    return False, "No analyses found"
                
                if progress_callback:
                    progress_callback(30, "Processing data...")
                
                # Create export directory if it doesn't exist
                export_dir = os.path.join(os.path.dirname(self.db_manager.db_path), 'exports')
                os.makedirs(export_dir, exist_ok=True)
                
                # Generate filename
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"all_analyses_{timestamp}"
                
                if format.lower() == 'csv':
                    filepath = os.path.join(export_dir, f"{filename}.csv")
                    if progress_callback:
                        progress_callback(50, "Writing CSV file...")
                    
                    with open(filepath, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            'Analysis ID', 'User', 'News Title', 'URL',
                            'Credibility Score', 'Analysis Date', 'Analysis Time',
                            'Keywords', 'Sentiment', 'Source Reliability'
                        ])
                        
                        for i, result in enumerate(results):
                            if progress_callback:
                                progress = 50 + (i * 40 // len(results))
                                progress_callback(progress, f"Writing record {i+1}/{len(results)}")
                            
                            writer.writerow([
                                result[0],  # analysis_id
                                result[1],  # username
                                result[2],  # news_title
                                result[3],  # news_url
                                result[4],  # credibility_score
                                result[5],  # analyzed_at
                                result[6],  # analysis_time
                                result[7],  # keywords
                                result[8],  # sentiment
                                result[9]   # source_reliability
                            ])
                
                elif format.lower() == 'json':
                    filepath = os.path.join(export_dir, f"{filename}.json")
                    if progress_callback:
                        progress_callback(50, "Writing JSON file...")
                    
                    export_data = []
                    for i, result in enumerate(results):
                        if progress_callback:
                            progress = 50 + (i * 40 // len(results))
                            progress_callback(progress, f"Processing record {i+1}/{len(results)}")
                        
                        export_data.append({
                            'analysis_id': result[0],
                            'user': result[1],
                            'news_title': result[2],
                            'url': result[3],
                            'credibility_score': result[4],
                            'analyzed_at': result[5],
                            'analysis_time': result[6],
                            'keywords': result[7],
                            'sentiment': result[8],
                            'source_reliability': result[9]
                        })
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(export_data, f, indent=4)
                
                else:
                    if progress_callback:
                        progress_callback(0, "Unsupported format")
                    return False, "Unsupported format"
                
                if progress_callback:
                    progress_callback(100, f"Export completed: {filepath}")
                
                return True, filepath
                
            except sqlite3.Error as e:
                if progress_callback:
                    progress_callback(0, f"Database error: {str(e)}")
                return False, f"Database error: {str(e)}"
            finally:
                conn.close()
                
        except Exception as e:
            if progress_callback:
                progress_callback(0, f"Export error: {str(e)}")
            return False, f"Export error: {str(e)}"

def main(page: ft.Page):
    page.title = "Ultimate Fake News Detection System"
    page.window_width = 1600
    page.window_height = 1000
    page.window_resizable = True
    page.padding = 0
    page.spacing = 0
    
    # Initialize managers
    db_manager = DatabaseManager()
    kaggle_manager = KaggleDatasetManager()
    ml_manager = AdvancedMLManager()
    news_manager = NewsFeedManager(db_manager)
    export_manager = ExportManager(db_manager)
    
    # Initialize ML models in background
    def initialize_models():
        try:
            # Try to load existing models first
            if not ml_manager.load_models():
                # If no models exist, download dataset and train
                success, df = kaggle_manager.download_dataset(None)
                if success:
                    ml_success = ml_manager.train_models(df, None)
                    if not ml_success:
                        print("Warning: Model training failed. Some features may be limited.")
                else:
                    print("Warning: Dataset download failed. Some features may be limited.")
        except Exception as e:
            print(f"Error initializing models: {str(e)}")
            print("Warning: Some features may be limited due to model initialization failure.")
    
    # Start model initialization in background
    model_init_thread = threading.Thread(target=initialize_models, daemon=True)
    model_init_thread.start()
    
    # Add model initialization status tracking
    model_init_status = ft.Ref[bool]()
    model_init_status.current = False
    
    def check_model_status():
        if ml_manager.is_trained:
            model_init_status.current = True
            page.update()
        elif not model_init_thread.is_alive():
            # If thread is dead and models aren't trained, something went wrong
            show_snackbar("Warning: Model initialization failed. Some features may be limited.", theme["warning"])
        else:
            # Check again in 1 second
            page.window_destroy = lambda: None  # Prevent window from closing during initialization
            page.window_destroy = lambda: page.window_destroy()
            threading.Timer(1.0, check_model_status).start()
    
    # Start checking model status
    check_model_status()
    
    # Current user state
    current_user_id = ft.Ref[int]()
    current_username = ft.Ref[str]()
    current_user_role = ft.Ref[str]()
    current_theme = ft.Ref[str]()
    current_theme.current = "light"
    
    # Enhanced color schemes
    themes = {
        "light": {
            "primary": "#2563eb",
            "primary_dark": "#1d4ed8",
            "secondary": "#f1f5f9",
            "accent": "#10b981",
            "danger": "#ef4444",
            "warning": "#f59e0b",
            "success": "#22c55e",
            "text": "#1e293b",
            "text_secondary": "#64748b",
            "bg": "#ffffff",
            "bg_secondary": "#f8fafc",
            "card_bg": "#ffffff",
            "border": "#e2e8f0",
            "gradient": ["#667eea", "#764ba2"],
            "sidebar_bg": "#f8fafc"
        },
        "dark": {
            "primary": "#3b82f6",
            "primary_dark": "#2563eb",
            "secondary": "#1e293b",
            "accent": "#10b981",
            "danger": "#ef4444",
            "warning": "#f59e0b",
            "success": "#22c55e",
            "text": "#f1f5f9",
            "text_secondary": "#94a3b8",
            "bg": "#0f172a",
            "bg_secondary": "#1e293b",
            "card_bg": "#1e293b",
            "border": "#334155",
            "gradient": ["#1e293b", "#334155"],
            "sidebar_bg": "#1e293b"
        }
    }
    
    def get_theme():
        return themes[current_theme.current]
    
    def toggle_theme():
        current_theme.current = "dark" if current_theme.current == "light" else "light"
        page.theme_mode = ft.ThemeMode.DARK if current_theme.current == "dark" else ft.ThemeMode.LIGHT
        
        if current_user_id.current:
            db_manager.update_theme_preference(current_user_id.current, current_theme.current)
            refresh_current_view()
    
    def show_snackbar(message, color=None):
        if color is None:
            color = get_theme()["primary"]
        page.snack_bar = ft.SnackBar(
            content=ft.Text(message, color="white", weight=ft.FontWeight.W_500),
            bgcolor=color,
            duration=4000,
            action="OK",
            action_color="white"
        )
        page.snack_bar.open = True
        page.update()
    
    def create_modern_card(child, padding=20, elevation=2, width=None):
        theme = get_theme()
        return ft.Container(
            content=child,
            padding=padding,
            bgcolor=theme["bg_secondary"],
            border_radius=12,
            shadow=ft.BoxShadow(
                spread_radius=1,
                blur_radius=15,
                color=ft.Colors.with_opacity(0.1, theme["text"]),
                offset=ft.Offset(0, 4)
            ) if elevation > 0 else None,
            width=width
        )
    
    def create_input_field(label, password=False, multiline=False, prefix_icon=None):
        theme = get_theme()
        return ft.TextField(
            label=label,
            password=password,
            multiline=multiline,
            min_lines=1 if not multiline else 4,
            max_lines=1 if not multiline else 8,
            border_radius=8,
            filled=True,
            bgcolor=theme["bg_secondary"],
            border_color=theme["border"],
            focused_border_color=theme["primary"],
            label_style=ft.TextStyle(color=theme["text_secondary"]),
            text_style=ft.TextStyle(color=theme["text"]),
            prefix_icon=prefix_icon,
            content_padding=ft.padding.symmetric(horizontal=16, vertical=12)
        )
    
    def create_modern_button(text, on_click, primary=True, width=None, icon=None):
        theme = get_theme()
        return ft.ElevatedButton(
            text=text,
            icon=icon,
            on_click=on_click,
            width=width,
            height=48,
            bgcolor=theme["primary"] if primary else theme["bg_secondary"],
            color="white" if primary else theme["text"],
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=8),
                elevation=2 if primary else 1,
                padding=ft.padding.symmetric(horizontal=24, vertical=12)
            )
        )
    
    def create_sidebar_item(icon, text, on_click, active=False):
        theme = get_theme()
        return ft.Container(
            content=ft.Row([
                ft.Icon(icon, color=theme["primary"] if active else theme["text_secondary"], size=20),
                ft.Text(text, color=theme["primary"] if active else theme["text"], weight=ft.FontWeight.W_500 if active else ft.FontWeight.NORMAL)
            ], spacing=12),
            padding=ft.padding.symmetric(horizontal=16, vertical=12),
            border_radius=8,
            bgcolor=theme["primary"] + "20" if active else "transparent",
            on_click=on_click,
            ink=True
        )
    
    # Current view state
    current_view = ft.Ref[str]()
    current_view.current = "dashboard"
    
    def refresh_current_view():
        if current_user_id.current:
            show_main_app()
        else:
            show_auth_page()
    
    def navigate_to(view_name):
        def handler(e):
            current_view.current = view_name
            show_main_app()
        return handler
    
    # Authentication Page with Enhanced UI
    def create_auth_page():
        theme = get_theme()

        username_field = create_input_field("Username", prefix_icon=Icons.PERSON)
        email_field = create_input_field("Email", prefix_icon=Icons.EMAIL)
        password_field = create_input_field("Password", password=True, prefix_icon=Icons.LOCK)
        confirm_password_field = create_input_field("Confirm Password", password=True, prefix_icon=Icons.LOCK)

        login_username = create_input_field("Username", prefix_icon=Icons.PERSON)
        login_password = create_input_field("Password", password=True, prefix_icon=Icons.LOCK)

        # Add password visibility toggle buttons
        def toggle_password_visibility(field):
            field.password = not field.password
            page.update()

        # Create password visibility toggle buttons
        password_toggle = ft.IconButton(
            icon=Icons.VISIBILITY_OFF,
            on_click=lambda e: toggle_password_visibility(password_field)
        )
        confirm_password_toggle = ft.IconButton(
            icon=Icons.VISIBILITY_OFF,
            on_click=lambda e: toggle_password_visibility(confirm_password_field)
        )
        login_password_toggle = ft.IconButton(
            icon=Icons.VISIBILITY_OFF,
            on_click=lambda e: toggle_password_visibility(login_password)
        )

        password_row = ft.Row([password_field, password_toggle], spacing=0)
        confirm_password_row = ft.Row([confirm_password_field, confirm_password_toggle], spacing=0)
        login_password_row = ft.Row([login_password, login_password_toggle], spacing=0)

        is_login = ft.Ref[bool]()
        is_login.current = True

        def toggle_mode(e):
            is_login.current = not is_login.current
            update_auth_form()

        def handle_login(e):
            if not login_username.value or not login_password.value:
                show_snackbar("Please fill in all fields", theme["danger"])
                return

            password_hash = hashlib.sha256(login_password.value.encode()).hexdigest()
            result = db_manager.authenticate_user(login_username.value, password_hash)

            if result:
                current_user_id.current = result[0]
                current_user_role.current = result[1]
                current_username.current = login_username.value
                current_theme.current = result[2] or "light"
                page.theme_mode = ft.ThemeMode.DARK if current_theme.current == "dark" else ft.ThemeMode.LIGHT

                db_manager.log_action(current_user_id.current, "login", f"User {current_username.current} logged in")
                show_snackbar(f"Welcome back, {current_username.current}!", theme["success"])

                page.clean()
                page.add(create_main_app())
                page.update()
            else:
                show_snackbar("Invalid username or password", theme["danger"])

        def handle_register(e):
            if not all([username_field.value, email_field.value, password_field.value, confirm_password_field.value]):
                show_snackbar("Please fill in all fields", theme["danger"])
                return

            if password_field.value != confirm_password_field.value:
                show_snackbar("Passwords do not match", theme["danger"])
                return

            if len(password_field.value) < 6:
                show_snackbar("Password must be at least 6 characters", theme["danger"])
                return

            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            if not re.match(email_pattern, email_field.value):
                show_snackbar("Invalid email format", theme["danger"])
                return

            password_hash = hashlib.sha256(password_field.value.encode()).hexdigest()
            success, user_id = db_manager.create_user(username_field.value, email_field.value, password_hash)

            if success:
                current_user_id.current = user_id
                current_user_role.current = "user"
                current_username.current = username_field.value
                current_theme.current = "light"

                db_manager.log_action(current_user_id.current, "register", f"New user registered: {current_username.current}")
                show_snackbar(f"Welcome, {current_username.current}!", theme["success"])

                current_view.current = "dashboard"
                page.clean()
                page.add(create_main_app())
                page.update()
            else:
                show_snackbar("Username or email already exists", theme["danger"])

        auth_container = ft.Ref[ft.Container]()

        def update_auth_form():
            if is_login.current:
                form_content = ft.Column([
                    ft.Text("Welcome Back! ", size=32, weight=ft.FontWeight.BOLD, color=theme["text"], selectable=False),
                    ft.Text("Sign in to continue your journey", size=16, color=theme["text_secondary"]),
                    ft.Container(height=32),
                    login_username,
                    ft.Container(height=16),
                    login_password_row,
                    ft.Container(height=24),
                    ft.ElevatedButton(
                        text="Sign In",
                        on_click=handle_login,
                        width=400,
                        height=48,
                        bgcolor="#111111" if current_theme.current == "light" else "#fff",
                        color="white" if current_theme.current == "light" else "#111111",
                        style=ft.ButtonStyle(
                            shape=ft.RoundedRectangleBorder(radius=8),
                            elevation=2,
                            padding=ft.padding.symmetric(horizontal=0, vertical=0)
                        )
                    ),
                    ft.Container(height=16),
                    ft.Row([
                        ft.Text("Don't have an account? ", color=theme["text_secondary"]),
                        ft.TextButton("Sign Up", on_click=toggle_mode, style=ft.ButtonStyle(color=theme["primary"]))
                    ], alignment=ft.MainAxisAlignment.CENTER),
                    ft.Container(height=24),
                    ft.Container(
                        content=ft.Column([
                            ft.Text("Demo Credentials:", size=14, weight=ft.FontWeight.BOLD, color=theme["text_secondary"]),
                            ft.Text("Admin: admin / admin123", size=13, color=theme["text_secondary"]),
                            ft.Text("User: user / user123", size=13, color=theme["text_secondary"])
                        ], spacing=2),
                        padding=ft.padding.symmetric(horizontal=16, vertical=12),
                        bgcolor=theme["bg_secondary"],
                        border_radius=8,
                        border=ft.border.all(1, theme["border"])
                    )
                ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=0)
            else:
                form_content = ft.Column([
                    ft.Text("Create Account ✨", size=32, weight=ft.FontWeight.BOLD, color=theme["text"], selectable=False),
                    ft.Text("Join our advanced fake news detection platform", size=16, color=theme["text_secondary"]),
                    ft.Container(height=32),
                    username_field,
                    ft.Container(height=16),
                    email_field,
                    ft.Container(height=16),
                    password_row,
                    ft.Container(height=16),
                    confirm_password_row,
                    ft.Container(height=24),
                    ft.ElevatedButton(
                        text="Create Account",
                        on_click=handle_register,
                        width=400,
                        height=48,
                        bgcolor="#111111" if current_theme.current == "light" else "#fff",
                        color="white" if current_theme.current == "light" else "#111111",
                        style=ft.ButtonStyle(
                            shape=ft.RoundedRectangleBorder(radius=8),
                            elevation=2,
                            padding=ft.padding.symmetric(horizontal=0, vertical=0)
                        )
                    ),
                    ft.Container(height=16),
                    ft.Row([
                        ft.Text("Already have an account? ", color=theme["text_secondary"]),
                        ft.TextButton("Sign In", on_click=toggle_mode, style=ft.ButtonStyle(color=theme["primary"]))
                    ], alignment=ft.MainAxisAlignment.CENTER)
                ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=0)

            auth_container.current.content = ft.Container(
                content=form_content,
                padding=ft.padding.symmetric(horizontal=40, vertical=48),
                width=440,
                bgcolor=theme["bg"],
                border_radius=16,
                shadow=ft.BoxShadow(
                    spread_radius=0,
                    blur_radius=32,
                    color=ft.Colors.with_opacity(0.10, "black"),
                    offset=ft.Offset(0, 8)
                )
            )
            page.update()

        auth_container.current = ft.Container()
        update_auth_form()

        left_panel = ft.Container(
            expand=1,
            gradient=ft.LinearGradient(
                begin=ft.alignment.top_left,
                end=ft.alignment.bottom_right,
                colors=["#a18cd1", "#fbc2eb"] if current_theme.current == "light" else ["#23243a", "#3a3b5a"]
            ),
            content=ft.Column([
                ft.Icon(ft.Icons.CHECK, size=64, color="white"),
                ft.Text("Enhanced Fake News", size=40, weight=ft.FontWeight.BOLD, color="white"),
                ft.Text("Detection System", size=22, color="white", opacity=0.9),
                ft.Container(height=24),
                ft.Text(
                    "🚀 Advanced AI-powered analysis with real-time verification",
                    size=16,
                    color="white",
                    text_align=ft.TextAlign.CENTER,
                    opacity=0.9
                ),
                ft.Container(height=32),
                ft.Column([
                    ft.Row([
                        ft.Icon(ft.Icons.PSYCHOLOGY, color="white", size=22),
                        ft.Text("Multiple ML Models", color="white", size=15, weight=ft.FontWeight.W_500)
                    ], spacing=10),
                    ft.Row([
                        ft.Icon(ft.Icons.VERIFIED, color="white", size=22),
                        ft.Text("Real-time Source Verification", color="white", size=15, weight=ft.FontWeight.W_500)
                    ], spacing=10),
                    ft.Row([
                        ft.Icon(ft.Icons.ANALYTICS, color="white", size=22),
                        ft.Text("Advanced Analytics Dashboard", color="white", size=15, weight=ft.FontWeight.W_500)
                    ], spacing=10),
                    ft.Row([
                        ft.Icon(ft.Icons.CLOUD_DOWNLOAD, color="white", size=22),
                        ft.Text("Export & Reporting", color="white", size=15, weight=ft.FontWeight.W_500)
                    ], spacing=10)
                ], spacing=12)
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER),
            padding=60
        )

        right_panel = ft.Container(
            expand=1,
            bgcolor=theme["bg"],
            content=ft.Column([
                ft.Row([
                    ft.IconButton(
                        icon=Icons.DARK_MODE if current_theme.current == "light" else Icons.LIGHT_MODE,
                        icon_color=theme["text"],
                        tooltip="Toggle theme",
                        on_click=lambda e: (toggle_theme(), update_auth_form()),
                        style=ft.ButtonStyle(
                            bgcolor=theme["bg_secondary"],
                            shape=ft.CircleBorder()
                        )
                    )
                ], alignment=ft.MainAxisAlignment.END),
                ft.Container(content=auth_container.current, alignment=ft.alignment.center, expand=True)
            ]),
            padding=60
        )

        return ft.Container(
            content=ft.Row([
                left_panel,
                right_panel
            ], expand=True),
            expand=True
        )
    
    def create_main_app():
        theme = get_theme()
     
        if not ml_manager.is_trained:
            ml_manager.load_models()
        
        def logout(e):
            db_manager.log_action(current_user_id.current, "logout", f"User {current_username.current} logged out")
            current_user_id.current = None
            current_username.current = None
            current_user_role.current = None
            show_auth_page()
    
        sidebar_items = [
            ("dashboard", Icons.DASHBOARD, "Dashboard"),
            ("analyze", Icons.FACT_CHECK, "Analyze News"),
            ("news_feed", Icons.FEED, "News Feed"),
            ("history", Icons.HISTORY, "History"),
            ("models", Icons.PSYCHOLOGY, "ML Models"),
            ("export", Icons.DOWNLOAD, "Export Data")
        ]
        
        if current_user_role.current == "admin":
            sidebar_items.extend([
                ("admin", Icons.ADMIN_PANEL_SETTINGS, "Admin Panel"),
                ("settings", Icons.SETTINGS, "System Settings")
            ])
        
        sidebar = ft.Container(
            content=ft.Column([
                ft.Container(
                    content=ft.Column([
                        ft.CircleAvatar(
                            content=ft.Text(current_username.current[0].upper(), color="white", weight=ft.FontWeight.BOLD),
                            bgcolor=theme["primary"],
                            radius=30
                        ),
                        ft.Text(current_username.current, color=theme["text"], weight=ft.FontWeight.BOLD, size=16),
                        ft.Text(current_user_role.current.title(), color=theme["text_secondary"], size=12)
                    ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=8),
                    padding=24,
                    border=ft.border.only(bottom=ft.BorderSide(1, theme["border"]))
                ),
              
                ft.Container(
                    content=ft.Column([
                        create_sidebar_item(icon, text, navigate_to(view), current_view.current == view)
                        for view, icon, text in sidebar_items
                    ], spacing=4),
                    padding=16,
                    expand=True
                ),

                ft.Container(
                    content=ft.Column([
                        ft.Divider(color=theme["border"]),
                        create_sidebar_item(
                            Icons.DARK_MODE if current_theme.current == "light" else Icons.LIGHT_MODE,
                            "Toggle Theme",
                            lambda e: toggle_theme()
                        ),
                        create_sidebar_item(Icons.LOGOUT, "Logout", logout)
                    ], spacing=4),
                    padding=16
                )
            ], spacing=0),
            width=280,
            bgcolor=theme["sidebar_bg"],
            border=ft.border.only(right=ft.BorderSide(1, theme["border"]))
        )
        
        main_content = create_view_content()
        
        return ft.Row([
            sidebar,
            ft.Container(
                content=ft.Column([
                    ft.Container(
                        content=ft.ListView(
                            controls=[main_content],
                            spacing=10,
                            padding=20,
                            expand=True,
                            auto_scroll=True
                        ),
                        expand=True
                    )
                ], expand=True),
                expand=True,
                bgcolor=theme["bg"],
                padding=32
            )
        ], expand=True, spacing=0)
    
    def create_view_content():
        view = current_view.current
        
        if view == "dashboard":
            return create_dashboard_view()
        elif view == "analyze":
            return create_analyze_view()
        elif view == "news_feed":
            return create_news_feed_view()
        elif view == "history":
            return create_history_view()
        elif view == "models":
            return create_models_view()
        elif view == "export":
            return create_export_view()
        elif view == "admin" and current_user_role.current == "admin":
            return create_admin_view()
        elif view == "settings" and current_user_role.current == "admin":
            return create_settings_view()
        else:
            return create_dashboard_view()
    
    def create_dashboard_view():
        theme = get_theme()
        
        stats = db_manager.get_system_stats()
     
        history = db_manager.get_user_history(current_user_id.current, limit=100)
        
        if history:
            scores = [record[1] for record in history]
            avg_score = sum(scores) / len(scores)
            fake_count = sum(1 for record in history if "fake" in record[2].lower())
            real_count = sum(1 for record in history if "real" in record[2].lower())
            uncertain_count = len(history) - fake_count - real_count
            
            recent_scores = [record[1] for record in history if (datetime.now() - datetime.strptime(record[5], '%Y-%m-%d %H:%M:%S')).days <= 7]
            recent_avg = sum(recent_scores) / len(recent_scores) if recent_scores else 0
            
            source_scores = [record[4] for record in history if record[4] is not None]
            source_avg = sum(source_scores) / len(source_scores) if source_scores else 0
        else:
            avg_score = 0
            fake_count = 0
            real_count = 0
            uncertain_count = 0
            recent_avg = 0
            source_avg = 0
        
        stats_cards = ft.Row([
            create_modern_card(
                ft.Column([
                    ft.Row([
                        ft.Icon(ft.Icons.PEOPLE, color=theme["primary"], size=32),
                        ft.Column([
                            ft.Text(str(stats['active_users']), size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text("Active Users", color=theme["text_secondary"])
                        ], spacing=0)
                    ], spacing=16)
                ], spacing=8),
                padding=24
            ),
            create_modern_card(
                ft.Column([
                    ft.Row([
                        ft.Icon(ft.Icons.ANALYTICS, color=theme["accent"], size=32),
                        ft.Column([
                            ft.Text(str(stats['total_analyses']), size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text("Total Analyses", color=theme["text_secondary"])
                        ], spacing=0)
                    ], spacing=16)
                ], spacing=8),
                padding=24
            ),
            create_modern_card(
                ft.Column([
                    ft.Row([
                        ft.Icon(ft.Icons.TRENDING_UP, color=theme["warning"], size=32),
                        ft.Column([
                            ft.Text(str(stats['recent_analyses']), size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text("Last 24 Hours", color=theme["text_secondary"])
                        ], spacing=0)
                    ], spacing=16)
                ], spacing=8),
                padding=24
            ),
            create_modern_card(
                ft.Column([
                    ft.Row([
                        ft.Icon(ft.Icons.SCORE, color=theme["success"], size=32),
                        ft.Column([
                            ft.Text(f"{avg_score:.1f}%", size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text("Avg. Credibility", color=theme["text_secondary"])
                        ], spacing=0)
                    ], spacing=16)
                ], spacing=8),
                padding=24
            )
        ], spacing=24)
        
        total_analyzed = fake_count + real_count + uncertain_count
        visualization_cards = ft.Row([
            create_modern_card(
                ft.Column([
                    ft.Text("Credibility Distribution", size=18, weight=ft.FontWeight.BOLD, color=theme["text"]),
                    ft.Container(height=16),
                    ft.Row([
                        ft.Column([
                            ft.Text(f"{fake_count}", size=32, weight=ft.FontWeight.BOLD, color=theme["danger"]),
                            ft.Text("Fake News", color=theme["text_secondary"]),
                            ft.Text(f"({(fake_count/total_analyzed*100):.1f}%)" if total_analyzed > 0 else "(0.0%)", color=theme["text_secondary"], size=12)
                        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                        ft.Column([
                            ft.Text(f"{real_count}", size=32, weight=ft.FontWeight.BOLD, color=theme["success"]),
                            ft.Text("Real News", color=theme["text_secondary"]),
                            ft.Text(f"({(real_count/total_analyzed*100):.1f}%)" if total_analyzed > 0 else "(0.0%)", color=theme["text_secondary"], size=12)
                        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                        ft.Column([
                            ft.Text(f"{uncertain_count}", size=32, weight=ft.FontWeight.BOLD, color=theme["warning"]),
                            ft.Text("Uncertain", color=theme["text_secondary"]),
                            ft.Text(f"({(uncertain_count/total_analyzed*100):.1f}%)" if total_analyzed > 0 else "(0.0%)", color=theme["text_secondary"], size=12)
                        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER)
                    ], alignment=ft.MainAxisAlignment.SPACE_EVENLY),
                    ft.Container(height=16),
                    ft.Text(f"Total Analyzed: {total_analyzed}", size=14, color=theme["text"], weight=ft.FontWeight.W_500),
                    ft.Container(height=8),
                    ft.Row([
                        ft.Container(
                            content=ft.Text("Fake", size=10, color="white"),
                            bgcolor=theme["danger"],
                            padding=ft.padding.symmetric(horizontal=8, vertical=4),
                            border_radius=4
                        ),
                        ft.Container(
                            content=ft.Text("Real", size=10, color="white"),
                            bgcolor=theme["success"],
                            padding=ft.padding.symmetric(horizontal=8, vertical=4),
                            border_radius=4
                        ),
                        ft.Container(
                            content=ft.Text("Uncertain", size=10, color="white"),
                            bgcolor=theme["warning"],
                            padding=ft.padding.symmetric(horizontal=8, vertical=4),
                            border_radius=4
                        )
                    ], alignment=ft.MainAxisAlignment.CENTER, spacing=8)
                ], spacing=0),
                padding=24,
                width=400
            ),
         
            create_modern_card(
                ft.Column([
                    ft.Text("Source Credibility", size=18, weight=ft.FontWeight.BOLD, color=theme["text"]),
                    ft.Container(height=16),
                    ft.Row([
                        ft.Icon(ft.Icons.VERIFIED, color=theme["success"], size=32),
                        ft.Column([
                            ft.Text(f"{source_avg:.1f}%", size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text("Average Source Score", color=theme["text_secondary"])
                        ], spacing=0)
                    ], spacing=16),
                    ft.Container(height=16),
                    ft.Text(
                        "Based on verified news sources and domain reputation",
                        size=12,
                        color=theme["text_secondary"],
                        italic=True
                    )
                ], spacing=0),
                padding=24,
                width=300
            ),
        
            create_modern_card(
                ft.Column([
                    ft.Text("Recent Performance", size=18, weight=ft.FontWeight.BOLD, color=theme["text"]),
                    ft.Container(height=16),
                    ft.Row([
                        ft.Icon(ft.Icons.TRENDING_UP, color=theme["warning"], size=32),
                        ft.Column([
                            ft.Text(f"{recent_avg:.1f}%", size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text("7-Day Average", color=theme["text_secondary"])
                        ], spacing=0)
                    ], spacing=16),
                    ft.Container(height=16),
                    ft.Text(
                        "Average credibility score over the last 7 days",
                        size=12,
                        color=theme["text_secondary"],
                        italic=True
                    )
                ], spacing=0),
                padding=24,
                width=300
            )
        ], spacing=24)
        
        quick_actions = create_modern_card(
            ft.Column([
                ft.Text("Quick Actions", size=20, weight=ft.FontWeight.BOLD, color=theme["text"]),
                ft.Container(height=16),
                ft.Row([
                    create_modern_button(
                        "Analyze News", 
                        lambda e: navigate_to("analyze"), 
                        icon=ft.Icons.FACT_CHECK,
                        primary=model_init_status.current
                    ),
                    create_modern_button(
                        "View History", 
                        lambda e: navigate_to("history"), 
                        primary=False, 
                        icon=ft.Icons.HISTORY
                    ),
                    create_modern_button(
                        "Export Data", 
                        lambda e: navigate_to("export"), 
                        primary=False, 
                        icon=ft.Icons.DOWNLOAD
                    )
                ], spacing=16),
                ft.Container(height=8),
                ft.Text(
                    "💡 ML models are initializing..." if not model_init_status.current else "✅ All systems ready",
                    size=12,
                    color=theme["warning"] if not model_init_status.current else theme["success"],
                    italic=True
                )
            ]),
            padding=24
        )
        
        return ft.Column([
            ft.Text("Dashboard", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Welcome to your fake news detection dashboard", color=theme["text_secondary"]),
            ft.Container(height=32),
            stats_cards,
            ft.Container(height=24),
            visualization_cards,
            ft.Container(height=24),
            quick_actions
        ], spacing=0)
    
    def create_analyze_view():
        theme = get_theme()
        
        news_input = create_input_field("Enter news text to analyze...", multiline=True)
        url_input = create_input_field("Enter news source URL (optional)", prefix_icon=ft.Icons.LINK)
        model_dropdown = ft.Dropdown(
            label="Select ML Model",
            options=[
                ft.dropdown.Option("auto", "Auto (Best Model)"),
                ft.dropdown.Option("logistic_regression", "Logistic Regression"),
                ft.dropdown.Option("random_forest", "Random Forest"),
                ft.dropdown.Option("gradient_boosting", "Gradient Boosting"),
                ft.dropdown.Option("svm", "Support Vector Machine"),
                ft.dropdown.Option("naive_bayes", "Naive Bayes")
            ],
            value="auto",
            filled=True,
            bgcolor=theme["bg_secondary"],
            border_color=theme["border"]
        )
        
        result_container = ft.Ref[ft.Container]()
        result_container.current = ft.Container(visible=False)
        
        def analyze_news(e):
            if not news_input.value or not news_input.value.strip():
                show_snackbar("Please enter some text to analyze", theme["danger"])
                return
            
            if not ml_manager.is_trained:
                show_snackbar("Training models... This may take a few minutes.", theme["warning"])
                
                def train_models():
                    success, df = kaggle_manager.download_dataset(None)
                    if success:
                        ml_success = ml_manager.train_models(df, None)
                        if ml_success:
                            show_snackbar("Models trained successfully! Analyzing news...", theme["success"])
                            analyze_text()
                        else:
                            show_snackbar("Model training failed!", theme["danger"])
                    else:
                        show_snackbar("Dataset preparation failed!", theme["danger"])
                
                threading.Thread(target=train_models, daemon=True).start()
                return
            
            analyze_text()
        
        def analyze_text():
            selected_model = model_dropdown.value if model_dropdown.value != "auto" else None
            
            try:
                score, verdict, confidence = ml_manager.predict(news_input.value, selected_model)
                
                source_score = None
                source_verdict = None
                if url_input.value and url_input.value.strip():
                    source_verifier = NewsSourceVerifier(db_manager)
                    source_score, source_verdict = source_verifier.verify_source(url_input.value.strip())

                if source_score:
                    combined_score = (score * 0.7) + (source_score * 0.3)
                else:
                    combined_score = score
               
                if combined_score > 70:
                    result_color = theme["success"]
                    icon = ft.Icons.CHECK_CIRCLE
                elif combined_score > 40:
                    result_color = theme["warning"]
                    icon = ft.Icons.WARNING
                else:
                    result_color = theme["danger"]
                    icon = ft.Icons.ERROR
               
                model_used = selected_model or ml_manager.best_model
                db_manager.save_analysis(
                    current_user_id.current,
                    news_input.value,
                    combined_score,
                    verdict,
                    url_input.value.strip() if url_input.value else None,
                    source_score
                )
              
                result_content = ft.Column([
                    ft.Row([
                        ft.Icon(icon, color=result_color, size=48),
                        ft.Column([
                            ft.Text("Analysis Complete", size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
                            ft.Text(verdict, size=18, color=result_color, weight=ft.FontWeight.W_500)
                        ], spacing=4)
                    ], spacing=20),
                    
                    ft.Container(height=24),
                    
                    ft.Column([
                        ft.Row([
                            ft.Text("Overall Credibility Score", size=16, weight=ft.FontWeight.W_500, color=theme["text"]),
                            ft.Text(f"{combined_score:.1f}%", size=20, weight=ft.FontWeight.BOLD, color=result_color)
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Container(height=8),
                        ft.ProgressBar(
                            value=combined_score/100, 
                            color=result_color, 
                            bgcolor=theme["border"], 
                            height=12
                        ),
                        ft.Container(height=16),
                        ft.Text(f"Confidence Level: {confidence:.2%}", size=14, color=theme["text_secondary"])
                    ]),
                    
                    ft.Container(height=24),
                    
                    ft.Column([
                        ft.Text("Analysis Breakdown", size=16, weight=ft.FontWeight.W_500, color=theme["text"]),
                        ft.Container(height=12),
                        ft.Row([
                            ft.Text("Text Analysis:", color=theme["text"]),
                            ft.Text(f"{score:.1f}%", color=theme["text"], weight=ft.FontWeight.W_500)
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                        ft.Row([
                            ft.Text("Model Used:", color=theme["text"]),
                            ft.Text(model_used or "Auto", color=theme["text"], weight=ft.FontWeight.W_500)
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)
                    ])
                ], spacing=0)
                
                if source_score:
                    result_content.controls.append(
                        ft.Row([
                            ft.Text("Source Credibility:", color=theme["text"]),
                            ft.Text(f"{source_score:.1f}%", color=theme["text"], weight=ft.FontWeight.W_500)
                        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)
                    )
                
                result_content.controls.append(ft.Container(height=24))
                result_content.controls.append(
                    ft.Container(
                        content=ft.Text(
                            "💡 This analysis combines multiple ML models with source verification. Always cross-check with reliable sources for important decisions.",
                            size=12,
                            color=theme["text_secondary"],
                            italic=True
                        ),
                        padding=16,
                        bgcolor=theme["bg_secondary"],
                        border_radius=8
                    )
                )
                
                result_container.current.content = create_modern_card(result_content, padding=32)
                result_container.current.visible = True
                page.update()
                
            except Exception as e:
                show_snackbar(f"Analysis failed: {str(e)}", theme["danger"])
        
        return ft.Column([
            ft.Text("Analyze News", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Enter news text and optional source URL for comprehensive AI analysis", color=theme["text_secondary"]),
            ft.Container(height=32),
            
            create_modern_card(
                ft.Column([
                    news_input,
                    ft.Container(height=16),
                    ft.Row([
                        ft.Container(content=url_input, expand=2),
                        ft.Container(content=model_dropdown, expand=1)
                    ], spacing=16),
                    ft.Container(height=24),
                    create_modern_button("Analyze News", analyze_news, width=200, icon=ft.Icons.PSYCHOLOGY)
                ], spacing=0),
                padding=24
            ),
            
            ft.Container(height=24),
            result_container.current
        ], spacing=0)
    
    def create_models_view():
        theme = get_theme()
        
        training_progress = ft.Ref[ft.ProgressBar]()
        training_text = ft.Ref[ft.Text]()
        training_container = ft.Ref[ft.Container]()
        
        training_progress.current = ft.ProgressBar(value=0, color=theme["primary"])
        training_text.current = ft.Text("", color=theme["text"])
        training_container.current = ft.Container(
            content=ft.Column([
                training_text.current,
                ft.Container(height=8),
                training_progress.current
            ], spacing=0),
            visible=False
        )
        
        def start_training(e):
            training_container.current.visible = True
            training_progress.current.value = 0
            training_text.current.value = "Initializing training..."
            page.update()
            
            def progress_callback(progress, message):
                training_progress.current.value = progress / 100
                training_text.current.value = message
                page.update()
            
            def train_thread():
                success, df = kaggle_manager.download_dataset(progress_callback)
                if success:
                    ml_success = ml_manager.train_models(df, progress_callback)
                    if ml_success:
                        show_snackbar("All models trained successfully!", theme["success"])
                        db_manager.log_action(current_user_id.current, "model_training", "Successfully trained ML models")
                    else:
                        show_snackbar("Model training failed!", theme["danger"])
                else:
                    show_snackbar("Dataset preparation failed!", theme["danger"])
                
                training_container.current.visible = False
                page.update()
            
            threading.Thread(target=train_thread, daemon=True).start()
     
        model_cards = []
        if ml_manager.model_performances:
            for model_name, performance in ml_manager.model_performances.items():
                is_best = model_name == ml_manager.best_model
                card_color = theme["success"] if is_best else theme["card_bg"]
                
                model_cards.append(
                    create_modern_card(
                        ft.Column([
                            ft.Row([
                                ft.Text(performance['name'], size=16, weight=ft.FontWeight.BOLD, color=theme["text"]),
                                ft.Container(
                                    content=ft.Text("BEST", size=10, color="white", weight=ft.FontWeight.BOLD),
                                    bgcolor=theme["success"],
                                    padding=ft.padding.symmetric(horizontal=8, vertical=4),
                                    border_radius=12,
                                    visible=is_best
                                )
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            ft.Container(height=12),
                            ft.Text(f"Accuracy: {performance['accuracy']:.2%}", color=theme["text"]),
                            ft.Text(f"CV Score: {performance['cv_mean']:.2%} ± {performance['cv_std']:.2%}", color=theme["text_secondary"], size=12)
                        ], spacing=0),
                        padding=16
                    )
                )
        
        return ft.Column([
            ft.Text("ML Models", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Manage and train machine learning models for fake news detection", color=theme["text_secondary"]),
            ft.Container(height=32),
        
            create_modern_card(
                ft.Column([
                    ft.Text("Model Training", size=20, weight=ft.FontWeight.BOLD, color=theme["text"]),
                    ft.Container(height=16),
                    ft.Text("Train multiple ML models on the latest fake news dataset", color=theme["text_secondary"]),
                    ft.Container(height=16),
                    create_modern_button("Start Training", start_training, icon=ft.Icons.PLAY_ARROW),
                    ft.Container(height=16),
                    training_container.current
                ], spacing=0),
                padding=24
            ),
            
            ft.Container(height=24),
       
            ft.Text("Model Performance", size=20, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Container(height=16),
            ft.Column(model_cards, spacing=12) if model_cards else ft.Text("No trained models available", color=theme["text_secondary"])
        ], spacing=0)
    
    def create_export_view():
        theme = get_theme()
   
        progress_dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text("Exporting..."),
            content=ft.Column([
                ft.ProgressBar(width=400),
                ft.Text("Preparing export...", size=14, color=theme["text_secondary"])
            ], tight=True, spacing=10),
            actions_alignment=ft.MainAxisAlignment.END
        )
        
        def show_progress(message):
            progress_dialog.content.controls[1].value = message
            page.dialog = progress_dialog
            page.update()
        
        def hide_progress():
            page.dialog = None
            page.update()
        
        def export_pdf(e):
            try:
                show_progress("Creating export directory...")
                
                export_dir = os.path.join(os.path.expanduser("~"), "Documents", "Fake News Detector", "exports")
                os.makedirs(export_dir, exist_ok=True)
           
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = os.path.join(export_dir, f"analysis_history_{current_user_id.current}_{timestamp}.pdf")
                
                show_progress("Generating PDF report...")
                success, result = export_manager.export_analysis_history_pdf(current_user_id.current, filename)
                
                hide_progress()
                
                if success:
                    show_snackbar(f"PDF exported successfully to: {filename}", theme["success"])
                    db_manager.log_action(current_user_id.current, "export", f"Exported analysis history to PDF: {filename}")
               
                    try:
                        os.startfile(export_dir)
                    except Exception as e:
                        show_snackbar(f"File exported but could not open folder: {str(e)}", theme["warning"])
                        show_snackbar(f"File location: {filename}", theme["info"])
                else:
                    show_snackbar(f"Export failed: {result}", theme["danger"])
            except Exception as e:
                hide_progress()
                show_snackbar(f"Export error: {str(e)}", theme["danger"])
        
        def export_csv(e):
            try:
                show_progress("Creating export directory...")

                export_dir = os.path.join(os.path.expanduser("~"), "Documents", "Fake News Detector", "exports")
                os.makedirs(export_dir, exist_ok=True)
            
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = os.path.join(export_dir, f"analysis_history_{current_user_id.current}_{timestamp}.csv")
                
                show_progress("Generating CSV file...")
                success, result = export_manager.export_analysis_history_csv(current_user_id.current, filename)
                
                hide_progress()
                
                if success:
                    show_snackbar(f"CSV exported successfully to: {filename}", theme["success"])
                    db_manager.log_action(current_user_id.current, "export", f"Exported analysis history to CSV: {filename}")
               
                    try:
                        os.startfile(export_dir)
                    except Exception as e:
                        show_snackbar(f"File exported but could not open folder: {str(e)}", theme["warning"])
                        show_snackbar(f"File location: {filename}", theme["info"])
                else:
                    show_snackbar(f"Export failed: {result}", theme["danger"])
            except Exception as e:
                hide_progress()
                show_snackbar(f"Export error: {str(e)}", theme["danger"])
 
        export_options = ft.Column([
            ft.Text("Export Options", size=24, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Choose your preferred export format", color=theme["text_secondary"]),
            ft.Container(height=32),
            
            ft.Row([
                ft.Container(
                    content=ft.Column([
                        ft.Icon(ft.Icons.PICTURE_AS_PDF, size=48, color=theme["primary"]),
                        ft.Container(height=16),
                        ft.Text("PDF Report", size=20, weight=ft.FontWeight.BOLD, color=theme["text"]),
                        ft.Text("Comprehensive analysis report with:", color=theme["text_secondary"]),
                        ft.Container(height=8),
                        ft.Column([
                            ft.Row([ft.Icon(ft.Icons.CHECK, size=16, color=theme["success"]), 
                                  ft.Text("Visual charts and graphs", color=theme["text"])]),
                            ft.Row([ft.Icon(ft.Icons.CHECK, size=16, color=theme["success"]), 
                                  ft.Text("Summary statistics", color=theme["text"])]),
                            ft.Row([ft.Icon(ft.Icons.CHECK, size=16, color=theme["success"]), 
                                  ft.Text("Detailed analysis history", color=theme["text"])])
                        ], spacing=8),
                        ft.Container(height=16),
                        create_modern_button("Export PDF", export_pdf, icon=ft.Icons.DOWNLOAD)
                    ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                    padding=24,
                    bgcolor=theme["bg_secondary"],
                    border_radius=12,
                    width=300
                ),
                
                ft.Container(width=32),
                
                ft.Container(
                    content=ft.Column([
                        ft.Icon(ft.Icons.TABLE_CHART, size=48, color=theme["accent"]),
                        ft.Container(height=16),
                        ft.Text("CSV Data", size=20, weight=ft.FontWeight.BOLD, color=theme["text"]),
                        ft.Text("Raw data export with:", color=theme["text_secondary"]),
                        ft.Container(height=8),
                        ft.Column([
                            ft.Row([ft.Icon(ft.Icons.CHECK, size=16, color=theme["success"]), 
                                  ft.Text("Complete analysis data", color=theme["text"])]),
                            ft.Row([ft.Icon(ft.Icons.CHECK, size=16, color=theme["success"]), 
                                  ft.Text("Metadata and statistics", color=theme["text"])]),
                            ft.Row([ft.Icon(ft.Icons.CHECK, size=16, color=theme["success"]), 
                                  ft.Text("Spreadsheet compatible", color=theme["text"])])
                        ], spacing=8),
                        ft.Container(height=16),
                        create_modern_button("Export CSV", export_csv, icon=ft.Icons.DOWNLOAD)
                    ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                    padding=24,
                    bgcolor=theme["bg_secondary"],
                    border_radius=12,
                    width=300
                )
            ], alignment=ft.MainAxisAlignment.CENTER)
        ], spacing=0)
        
        return export_options
    
    def create_news_feed_view():
        theme = get_theme()
        
        news_container = ft.Ref[ft.Container]()
        news_container.current = ft.Container()
        
        def auto_analyze_news(e):
            def analyze_thread():
                try:
                    conn = sqlite3.connect(db_manager.db_path)
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT id, title, description, url, source
                        FROM news_feeds 
                        WHERE analysis_status = 'pending'
                        ORDER BY published_at DESC
                    """)
                    articles = cursor.fetchall()
                    
                    if not articles:
                        show_snackbar("No new articles to analyze", theme["info"])
                        return
                    
                    show_snackbar(f"Analyzing {len(articles)} articles...", theme["info"])
                    
                    for i, article in enumerate(articles):
                        article_id, title, description, url, source = article
                        
                        text_to_analyze = f"{title}\n{description}" if description else title
                       
                        score, verdict, confidence = ml_manager.predict(text_to_analyze)
                      
                        source_score = None
                        if url:
                            source_verifier = NewsSourceVerifier(db_manager)
                            source_score, _ = source_verifier.verify_source(url)
                     
                        if source_score:
                            combined_score = (score * 0.7) + (source_score * 0.3)
                        else:
                            combined_score = score
                  
                        cursor.execute("""
                            UPDATE news_feeds 
                            SET credibility_score = ?, analysis_status = 'analyzed'
                            WHERE id = ?
                        """, (combined_score, article_id))

                        db_manager.save_analysis(
                            current_user_id.current,
                            text_to_analyze,
                            combined_score,
                            verdict,
                            url,
                            source_score
                        )
                        
                        progress = (i + 1) * 100 // len(articles)
                        show_snackbar(f"Analyzing articles... {progress}%", theme["info"])
                    
                    conn.commit()
                    conn.close()
                    
                    show_snackbar("Analysis complete!", theme["success"])
                    load_news_feed()
                    
                except Exception as e:
                    show_snackbar(f"Analysis failed: {str(e)}", theme["danger"])
            
            threading.Thread(target=analyze_thread, daemon=True).start()
        
        def fetch_news(e):
            def progress_callback(progress, message):
                pass
            
            def fetch_thread():
                success, count = news_manager.fetch_latest_news(progress_callback)
                if success:
                    show_snackbar(f"Fetched {count} news articles", theme["success"])
                    load_news_feed()
                    auto_analyze_news(None)
                else:
                    show_snackbar("Failed to fetch news", theme["danger"])
            
            threading.Thread(target=fetch_thread, daemon=True).start()
        
        def load_news_feed():
            news_data = news_manager.get_recent_news(20)
            
            if not news_data:
                news_container.current.content = ft.Text("No news articles available", color=theme["text_secondary"])
            else:
                news_items = []
                for article in news_data:
                    title, description, url, source, published_at, credibility_score, analysis_status = article
                    
                    if credibility_score:
                        if credibility_score > 70:
                            cred_color = theme["success"]
                        elif credibility_score > 40:
                            cred_color = theme["warning"]
                        else:
                            cred_color = theme["danger"]
                    else:
                        cred_color = theme["text_secondary"]
                    
                    news_items.append(
                        create_modern_card(
                            ft.Column([
                                ft.Row([
                                    ft.Text(title, size=16, weight=ft.FontWeight.BOLD, color=theme["text"]),
                                    ft.Container(
                                        content=ft.Text(
                                            f"{credibility_score:.0f}%" if credibility_score else "Pending",
                                            color="white",
                                            size=12,
                                            weight=ft.FontWeight.BOLD
                                        ),
                                        bgcolor=cred_color,
                                        padding=ft.padding.symmetric(horizontal=8, vertical=4),
                                        border_radius=12
                                    )
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                                ft.Container(height=8),
                                ft.Text(description or "No description available", color=theme["text_secondary"], size=14),
                                ft.Container(height=8),
                                ft.Row([
                                    ft.Text(source, color=theme["primary"], size=12, weight=ft.FontWeight.W_500),
                                    ft.Text(str(published_at).split()[0] if published_at else "Unknown", color=theme["text_secondary"], size=12)
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN)
                            ], spacing=0),
                            padding=16
                        )
                    )
                
                news_container.current.content = ft.Column(news_items, spacing=12)
            
            page.update()
        
        load_news_feed()
        
        return ft.Column([
            ft.Text("News Feed", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Real-time news analysis and verification", color=theme["text_secondary"]),
            ft.Container(height=32),
            
            ft.Row([
                create_modern_button("Refresh Feed", fetch_news, icon=ft.Icons.REFRESH),
                create_modern_button("Auto-Analyze", auto_analyze_news, primary=False, icon=ft.Icons.AUTO_MODE)
            ], spacing=16),
            
            ft.Container(height=24),
            news_container.current
        ], spacing=0)
    
    def create_history_view():
        theme = get_theme()
        
        history_container = ft.Ref[ft.Container]()
        history_container.current = ft.Container()
        
        def load_history():
            history_data = db_manager.get_user_history(current_user_id.current, 20)
            
            if not history_data:
                history_container.current.content = ft.Text("No analysis history available", color=theme["text_secondary"])
            else:
                history_items = []
                for item in history_data:
                    text_content, pred_score, pred_label, source_url, source_cred, analyzed_at = item
                    
                    display_text = text_content[:150] + "..." if len(text_content) > 150 else text_content
                    
                    score_color = theme["success"] if pred_score > 70 else theme["warning"] if pred_score > 40 else theme["danger"]
                    
                    history_items.append(
                        create_modern_card(
                            ft.Column([
                                ft.Row([
                                    ft.Container(
                                        content=ft.Text(f"{pred_score:.1f}%", color="white", weight=ft.FontWeight.BOLD, size=12),
                                        bgcolor=score_color,
                                        padding=ft.padding.symmetric(horizontal=12, vertical=6),
                                        border_radius=16
                                    ),
                                    ft.Text(analyzed_at.split()[0], color=theme["text_secondary"], size=12)
                                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                                ft.Container(height=12),
                                ft.Text(display_text, color=theme["text"], size=14),
                                ft.Container(height=8),
                                ft.Text(pred_label, color=score_color, size=12, weight=ft.FontWeight.W_500),
                                ft.Container(height=8, visible=bool(source_url)),
                                ft.Text(f"Source: {source_url}", color=theme["text_secondary"], size=11, visible=bool(source_url))
                            ], spacing=0),
                            padding=16
                        )
                    )
                
                history_container.current.content = ft.Column(history_items, spacing=12)
            
            page.update()
        
        load_history()
        
        return ft.Column([
            ft.Text("Analysis History", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Your recent fake news analysis results", color=theme["text_secondary"]),
            ft.Container(height=32),
            
            create_modern_button("Refresh", lambda e: load_history(), primary=False, icon=ft.Icons.REFRESH),
            ft.Container(height=24),
            history_container.current
        ], spacing=0)
    
    def create_admin_view():
        theme = get_theme()
        
        users_container = ft.Ref[ft.Container]()
        users_container.current = ft.Container()
        
        def load_users():
            users_data = db_manager.get_all_users()
            
            if not users_data:
                users_container.current.content = ft.Text("No users found", color=theme["text_secondary"])
            else:
                user_items = []
                for user in users_data:
                    user_id, username, email, role, created_at, last_login, is_active = user
                    
                    status_color = theme["success"] if is_active else theme["danger"]
                    status_text = "Active" if is_active else "Inactive"
                    
                    def toggle_user_status(user_id, current_status):
                        def handler(e):
                            new_status = not current_status
                            db_manager.update_user_status(user_id, new_status)
                            show_snackbar(f"User status updated", theme["success"])
                            load_users()
                        return handler
                    
                    user_items.append(
                        create_modern_card(
                            ft.Row([
                                ft.Column([
                                    ft.Text(username, size=16, weight=ft.FontWeight.BOLD, color=theme["text"]),
                                    ft.Text(email, color=theme["text_secondary"], size=12),
                                    ft.Text(f"Role: {role.title()}", color=theme["text"], size=12)
                                ], spacing=4),
                                ft.Column([
                                    ft.Container(
                                        content=ft.Text(status_text, color="white", size=10, weight=ft.FontWeight.BOLD),
                                        bgcolor=status_color,
                                        padding=ft.padding.symmetric(horizontal=8, vertical=4),
                                        border_radius=12
                                    ),
                                    ft.TextButton(
                                        "Toggle Status",
                                        on_click=toggle_user_status(user_id, is_active),
                                        style=ft.ButtonStyle(color=theme["primary"])
                                    )
                                ], horizontal_alignment=ft.CrossAxisAlignment.END, spacing=8)
                            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                            padding=16
                        )
                    )
                
                users_container.current.content = ft.Column(user_items, spacing=12)
            
            page.update()

        load_users()
        
        return ft.Column([
            ft.Text("Admin Panel", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Manage users and system settings", color=theme["text_secondary"]),
            ft.Container(height=32),
            
            create_modern_button("Refresh Users", lambda e: load_users(), primary=False, icon=ft.Icons.REFRESH),
            ft.Container(height=24),
            users_container.current
        ], spacing=0)
    
    def create_settings_view():
        theme = get_theme()
        
        kaggle_username = create_input_field("Kaggle Username", prefix_icon=ft.Icons.PERSON)
        kaggle_key = create_input_field("Kaggle API Key", password=True, prefix_icon=ft.Icons.KEY)
        news_api_key = create_input_field("News API Key", password=True, prefix_icon=ft.Icons.API)
        
        def save_kaggle_settings(e):
            if kaggle_username.value and kaggle_key.value:
                success, message = kaggle_manager.setup_kaggle_credentials(kaggle_username.value, kaggle_key.value)
                if success:
                    show_snackbar(message, theme["success"])
                    db_manager.log_action(current_user_id.current, "settings", "Updated Kaggle API credentials")
                else:
                    show_snackbar(message, theme["danger"])
            else:
                show_snackbar("Please fill in both fields", theme["warning"])
        
        def save_news_settings(e):
            if news_api_key.value:
                success, message = news_manager.setup_news_api(news_api_key.value)
                if success:
                    show_snackbar(message, theme["success"])
                    db_manager.log_action(current_user_id.current, "settings", "Updated News API credentials")
                else:
                    show_snackbar(message, theme["danger"])
            else:
                show_snackbar("Please enter API key", theme["warning"])
        
        return ft.Column([
            ft.Text("System Settings", size=32, weight=ft.FontWeight.BOLD, color=theme["text"]),
            ft.Text("Configure API keys and system parameters", color=theme["text_secondary"]),
            ft.Container(height=32),
            
            create_modern_card(
                ft.Column([
                    ft.Text("Kaggle API Configuration", size=18, weight=ft.FontWeight.BOLD, color=theme["text"]),
                    ft.Container(height=16),
                    kaggle_username,
                    ft.Container(height=12),
                    kaggle_key,
                    ft.Container(height=16),
                    create_modern_button("Save Kaggle Settings", save_kaggle_settings, icon=ft.Icons.SAVE)
                ], spacing=0),
                padding=24
            ),
            
            ft.Container(height=24),
            
            create_modern_card(
                ft.Column([
                    ft.Text("News API Configuration", size=18, weight=ft.FontWeight.BOLD, color=theme["text"]),
                    ft.Container(height=16),
                    news_api_key,
                    ft.Container(height=16),
                    create_modern_button("Save News Settings", save_news_settings, icon=ft.Icons.SAVE)
                ], spacing=0),
                padding=24
            )
        ], spacing=0)

    class NewsSourceVerifier:
        def __init__(self, db_manager):
            self.db_manager = db_manager
            self.credible_sources = {
                'reuters.com': 95, 'apnews.com': 95, 'bbc.com': 90, 'npr.org': 90,
                'cnn.com': 80, 'nytimes.com': 85, 'washingtonpost.com': 85,
                'theguardian.com': 85, 'wsj.com': 90, 'abcnews.go.com': 80,
                'cbsnews.com': 80, 'nbcnews.com': 80, 'usatoday.com': 75,
                'time.com': 80, 'newsweek.com': 75, 'economist.com': 90
            }
            
            self.unreliable_sources = {
                'infowars.com': 5, 'naturalnews.com': 10, 'beforeitsnews.com': 15,
                'worldnewsdailyreport.com': 5, 'theonion.com': 0, 'clickhole.com': 0,
                'satirewire.com': 0, 'fakenewswebsite.com': 5
            }
        
        def extract_domain(self, url):
            try:
                parsed = urlparse(url)
                domain = parsed.netloc.lower()
                if domain.startswith('www.'):
                    domain = domain[4:]
                return domain
            except:
                return None
        
        def verify_source(self, url):
            if not url:
                return None, "No URL provided"
            
            domain = self.extract_domain(url)
            if not domain:
                return None, "Invalid URL"
            
            if domain in self.credible_sources:
                score = self.credible_sources[domain]
                return score, f"Highly credible source (Score: {score}/100)"
            
            if domain in self.unreliable_sources:
                score = self.unreliable_sources[domain]
                return score, f"Known unreliable source (Score: {score}/100)"
            
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT credibility_score FROM news_sources WHERE domain = ?", (domain,))
            result = cursor.fetchone()
            conn.close()
            
            if result:
                score = result[0]
                return score, f"Previously analyzed source (Score: {score}/100)"
            
            return 50, f"Unknown source - manual verification recommended"
    
    def show_auth_page():
        page.clean()
        page.add(create_auth_page())
        page.update()
    
    def show_main_app():
        page.clean()
        page.add(create_main_app())
        page.update()
    
    show_auth_page()

if __name__ == "__main__":
    print("🚀 Starting Ultimate Fake News Detection System...")
    print("📋 Default admin credentials: username='admin', password='admin123'")
    print("🔧 Features: ML Models, Real-time News, Export, User Management, Dark Mode")
    ft.app(target=main)