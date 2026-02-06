import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import os
import random
import pygame
import time

# Load dataset
df = pd.read_csv("dataset.csv")

X = df["text"]
y = df["emotion"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# NLP model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Songs folder mapping
song_folders = {
    "happy": "songs/happy",
    "sad": "songs/sad",
    "angry": "songs/angry",
    "calm": "songs/calm",
    "excited": "songs/excited"
}

# Function to play songs
def play_song(song_path):
    pygame.mixer.init()
    pygame.mixer.music.load(song_path)
    pygame.mixer.music.play()
    print(f"🎵 Playing: {os.path.basename(song_path)}")
    while pygame.mixer.music.get_busy():
        time.sleep(1)  # wait until song finishes

# User input
print("\n🎧 Emotion-Based Music Player 🎧")
user_text = input("How are you feeling today? ")

predicted_emotion = model.predict([user_text])[0]
print("\nPredicted Emotion:", predicted_emotion)

# Pick a random song from the emotion folder
emotion_folder = song_folders[predicted_emotion]
songs_list = [os.path.join(emotion_folder, f) for f in os.listdir(emotion_folder) if f.endswith(".mp3")]

if songs_list:
    song_to_play = random.choice(songs_list)
    play_song(song_to_play)
else:
    print("No songs found for this emotion!")
