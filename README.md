🏥 MedVision: AI-Powered Heart Disease Predictor

"MedVision" ek advanced Machine Learning application hai jo medical parameters ka use karke kisi vyakti mein heart disease hone ke risk ko predict karti hai. Is project ka main objective healthcare mein AI ki takat ko simple aur accessible banana hai.

🌟 Key Highlights
* Predictive Intelligence:** User ke inputs (jaise Age, Cholesterol, Resting BP, Max Heart Rate) ko analyze karke model turant result deta hai.
* Modern Gradient UI:** Streamlit ka use karke ek custom teal-blue gradient interface design kiya gaya hai, jo dark mode mein bhi high readability aur professional look deta hai.
* Batch Analysis:** Single prediction ke saath-saath, users poori CSV file upload karke multiple patients ka data ek saath process kar sakte hain aur results download kar sakte hain.
* Clean & Focused UX:** Interface se har tarah ke distractions (jaise blinking cursors) ko CSS se optimize kiya gaya hai taaki focus sirf data par rahe.

🛠️ Technical Architecture
* Backend: Python 3.x
* Machine Learning: Scikit-learn (Random Forest/Logistic Regression models), Joblib for model serialization.
* Data Handling: Pandas aur NumPy ka use karke data preprocessing aur one-hot encoding perform ki gayi hai.
* Frontend: Streamlit framework jisne custom CSS injections ke saath UI ko customize kiya gaya hai.

📂 Repository Structure
* `app.py`: Application ka core logic aur UI design.
* `model.pkl`: Pre-trained ML model file.
* `accuracy.pkl`: Model ki performance metrics store karne ke liye.
* `requirements.txt`: Project run karne ke liye zaroori libraries ki list.

🚀 How to Use
Sirf repository clone karein, dependencies install karein aur `streamlit run app.py` command se ise apne local machine par chalaein. Ye project medical researchers aur students ke liye ek perfect base hai jo AI in Healthcare mein kaam karna chahte hain.
