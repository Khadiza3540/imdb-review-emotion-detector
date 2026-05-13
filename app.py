import sys
import pickle


# Load model FIRST
with open("sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load vectorizer FIRST
with open("tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)


# Import PySide6 AFTER model loading
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout
)
from PySide6.QtCore import Qt


def show_emotion(review, sentiment):
    review = review.lower()

    if "not good" in review or "not so good" in review or "average" in review:
        return "Neutral / Disappointed 😐"

    elif "amazing" in review or "fantastic" in review or "excellent" in review:
        return "Excited 🤩"

    elif "love" in review or "loved" in review:
        return "Loved ❤️"

    elif "worst" in review or "terrible" in review or "hate" in review:
        return "Angry 😠"

    elif "boring" in review or "poor" in review or "bad" in review:
        return "Disappointed 😞"

    elif sentiment == "positive":
        return "Happy 😊"

    elif sentiment == "negative":
        return "Sad 😢"

    else:
        return "Neutral 😐"


class EmotionApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("IMDB Review Emotion Detector")
        self.resize(600, 450)

        self.setStyleSheet("""
            QWidget {
                background-color: #121212;
                color: white;
                font-size: 16px;
            }

            QTextEdit {
                background-color: #1e1e1e;
                border: 2px solid #333;
                border-radius: 10px;
                padding: 10px;
                color: white;
            }

            QPushButton {
                background-color: #00b894;
                border: none;
                padding: 12px;
                border-radius: 10px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #00cec9;
            }

            QLabel {
                font-size: 18px;
            }
        """)

        layout = QVBoxLayout()

        self.title = QLabel("🎬 Movie Review Emotion Detector")
        self.title.setAlignment(Qt.AlignCenter)

        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("Enter movie review...")

        self.button = QPushButton("Detect Emotion")
        self.button.clicked.connect(self.detect_emotion)

        self.result_label = QLabel("")
        self.result_label.setAlignment(Qt.AlignCenter)

        layout.addWidget(self.title)
        layout.addWidget(self.text_input)
        layout.addWidget(self.button)
        layout.addWidget(self.result_label)

        self.setLayout(layout)

    def detect_emotion(self):
        review = self.text_input.toPlainText().strip()

        if review == "":
            self.result_label.setText("Please enter a review.")
            return

        review_vector = tfidf.transform([review])
        prediction = model.predict(review_vector)[0]
        emotion = show_emotion(review, prediction)

        self.result_label.setText(
            f"Sentiment: {prediction}\nEmotion: {emotion}"
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = EmotionApp()
    window.show()
    sys.exit(app.exec())