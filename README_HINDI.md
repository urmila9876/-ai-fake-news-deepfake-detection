# AI-Based Fake News & Deepfake Detection System

यह BCA (AI/ML) 5th Semester के लिए एक शुरुआती Flask project है। इसमें दो modules हैं:
1. Fake News Detection: News text को TF-IDF और Logistic Regression से classify करता है।
2. Deepfake Media: Image/video upload करके file की technical details दिखाता है।

## जरूरी बात
इस starter version में Deepfake Detection के लिए trained deepfake AI model शामिल नहीं है। इसलिए यह image/video को Real या Fake घोषित नहीं करता। वास्तविक deepfake prediction के लिए labelled dataset पर trained model जोड़ना होगा। इसी तरह Fake News model को भी अपने सही और भरोसेमंद dataset से train करना जरूरी है। `data/news.csv` की sample entries केवल software pipeline test करने के लिए हैं; इनसे वास्तविक accuracy का दावा नहीं किया जा सकता।

## Windows / VS Code में चलाने का तरीका

1. ZIP extract करें।
2. VS Code में `AI_Fake_News_Deepfake_Detection` folder खोलें।
3. Terminal खोलें और चलाएँ:

```bash
python -m venv venv
venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

4. Fake News model train करें:

```bash
python train_news_model.py
```

5. Flask app चलाएँ:

```bash
python app.py
```

6. Terminal में दिखने वाला local address browser में खोलें, सामान्यतः `http://127.0.0.1:5000`.

## Dataset कैसे रखें

`data/news.csv` में दो columns होने चाहिए:
- `text`: news article/headline
- `label`: `Real` या `Fake`

अपने शिक्षक/विश्वसनीय dataset provider से प्राप्त पर्याप्त labelled examples डालें। दोनों classes में पर्याप्त और balanced examples रखें। Sample dataset छोटा है और केवल training code चलाने के demonstration के लिए है।

## Project folders

- `app.py` – Flask application
- `news_detector.py` – Fake News prediction
- `train_news_model.py` – ML model training
- `media_detector.py` – Image/video upload screening
- `templates/` – Web pages
- `static/style.css` – Design
- `data/news.csv` – Example dataset
- `models/` – Trained model यहाँ save होगा
- `uploads/` – Uploaded media यहाँ temporarily save होगी

## Viva में बताने योग्य
- TF-IDF text को numerical features में बदलता है।
- Logistic Regression text classification algorithm है।
- Flask Python web framework है।
- OpenCV image/video files को read करने में मदद करता है।
- Prediction को final truth नहीं मानना चाहिए; human fact-checking जरूरी है।
