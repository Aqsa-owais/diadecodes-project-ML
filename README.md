# 🩺 DiaDecode - Diabetes Analysis Dashboard

A professional Streamlit dashboard for analyzing the Pima Indians Diabetes Dataset with comprehensive EDA and machine learning model comparisons.

## ✨ Features

### 📈 Dataset Overview
- **Patient Statistics**: Total patients, diabetic vs non-diabetic counts
- **Diabetes Rate**: Overall prevalence in the dataset
- **Feature Descriptions**: Detailed explanation of all medical measurements
- **Statistical Summary**: Comprehensive descriptive statistics

### 🔍 Exploratory Data Analysis
- **Interactive Visualizations**: Histograms, pie charts, and distribution plots
- **Correlation Analysis**: Feature correlation heatmap
- **Outcome Analysis**: Diabetes distribution and key health metrics
- **Feature Comparisons**: Side-by-side analysis of diabetic vs non-diabetic patients

### 🤖 Machine Learning Models
- **7 Different Algorithms**: Random Forest, Logistic Regression, Decision Tree, Gradient Boosting, KNN, Naive Bayes, SVM
- **Performance Metrics**: Accuracy, Precision, Recall, and training speed
- **Model Visualizations**: Confusion matrix, ROC curves, feature importance
- **SMOTE Balancing**: Handles class imbalance for better predictions

### 📋 Model Comparison
- **Performance Table**: Side-by-side comparison of all models
- **Interactive Charts**: Bar charts for metrics and speed comparison
- **Recommendations**: Best model suggestions for different use cases

## 🎨 Design Features

- **Soft Color Palette**: Professional healthcare-appropriate colors
- **Clean Layout**: Intuitive navigation and organized sections
- **Responsive Design**: Works on desktop and mobile devices
- **Interactive Elements**: Plotly charts with hover effects and zoom
- **Professional Typography**: Easy-to-read fonts and proper spacing

## 🚀 Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Dashboard**:
   ```bash
   python run_dashboard.py
   ```
   
   Or directly with Streamlit:
   ```bash
   streamlit run app.py
   ```

3. **Open Browser**: Navigate to `http://localhost:8501`

## 📊 Dataset Information

The dashboard uses the **Pima Indians Diabetes Dataset** with the following features:

| Feature | Description |
|---------|-------------|
| **Pregnancies** | Number of times pregnant |
| **Glucose** | Plasma glucose concentration (2-hour OGTT) |
| **BloodPressure** | Diastolic blood pressure (mm Hg) |
| **SkinThickness** | Triceps skinfold thickness (mm) |
| **Insulin** | 2-Hour serum insulin (µU/ml) |
| **BMI** | Body Mass Index (kg/m²) |
| **DiabetesPedigreeFunction** | Genetic risk estimate |
| **Age** | Patient's age in years |
| **Outcome** | Diabetes diagnosis (0=No, 1=Yes) |

## 🔧 Technical Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn, Imbalanced-learn
- **Styling**: Custom CSS for professional appearance

## 💡 Key Insights

The dashboard reveals several important patterns:

- **Glucose** is the strongest predictor of diabetes
- **BMI** shows significant correlation with diabetes risk
- **Age** and **Pregnancies** are moderate risk factors
- **Random Forest** typically performs best for this dataset
- **Class imbalance** is handled using SMOTE technique

## 🎯 Use Cases

- **Healthcare Analytics**: Understanding diabetes risk factors
- **Medical Education**: Teaching ML applications in healthcare
- **Research**: Exploring predictive modeling techniques
- **Clinical Decision Support**: Identifying high-risk patients

## 📱 Navigation

The dashboard includes four main sections:

1. **📈 Dataset Overview**: Basic statistics and dataset information
2. **🔍 Exploratory Data Analysis**: Interactive visualizations and insights
3. **🤖 Machine Learning Models**: Best model performance and visualizations
4. **📋 Model Comparison**: Comprehensive comparison of all algorithms

## 🔒 Data Privacy

This dashboard uses synthetic data based on the original Pima Indians Diabetes Dataset structure. No real patient data is stored or transmitted.

---

**Built with ❤️ for healthcare analytics and machine learning education**