# AI-Based Animal Injury Detection System
## Aastha Goyanka (B3-17) | Nirali Banubakode (B3-13)

---

## How to Run the Project

### Step 1 — Install Python
Download Python 3.10 from: https://www.python.org/downloads/
Make sure to check "Add Python to PATH" during installation.

### Step 2 — Install Requirements
Open Command Prompt (cmd) in the project folder and run:
```
pip install -r requirements.txt
```

### Step 3 — Run the App
```
python app.py
```

### Step 4 — Open in Browser
Open your browser and go to:
```
http://127.0.0.1:5000
```

---

## How to Create .EXE File (Optional)

### Step 1 — Install PyInstaller
```
pip install pyinstaller
```

### Step 2 — Build the EXE
```
pyinstaller --onefile --add-data "templates;templates" --add-data "uploads;uploads" app.py
```

### Step 3 — Find Your EXE
Look in the `dist` folder — you will find `app.exe`

### Step 4 — Run the EXE
Double-click `app.exe`, then open browser at http://127.0.0.1:5000

---

## Project Structure
```
code/
  app.py              <- Main Python file
  requirements.txt    <- Libraries needed
  templates/
    index.html        <- Web interface
  uploads/            <- Uploaded images saved here (auto-created)
```

---

## Sample Output
```
Prediction  : Injured
Confidence  : 85%
Message     : Please consult a veterinarian immediately!
```

---

## Viva Questions & Answers

**Q1. What is the purpose of this project?**
A: To detect whether an animal is injured or healthy using AI and a simple web interface.

**Q2. Which programming language is used?**
A: Python — because it is easy to learn and has many AI libraries.

**Q3. What is OpenCV used for?**
A: OpenCV is used to read and process image files, and to detect red color (which may indicate wounds).

**Q4. What is MobileNetV2?**
A: MobileNetV2 is a pre-trained AI model that can recognize 1000 types of objects in images. We use it to analyze animal images.

**Q5. What does "confidence" mean in the result?**
A: Confidence is the percentage showing how sure the AI is about its prediction. Example: 85% confidence means the AI is 85% sure the animal is injured.
