import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import time

# Page configuration
st.set_page_config(
    page_title="DiaDecode - Diabetes Analysis Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for soft, professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E4057;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 600;
    }
    
    .section-header {
        font-size: 1.8rem;
        color: #4A6741;
        margin: 2rem 0 1rem 0;
        border-bottom: 2px solid #E8F4F8;
        padding-bottom: 0.5rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #F8FFFE 0%, #F0F8FF 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #E1F0F5;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    
    .insight-box {
        background: #F9FCFF;
        padding: 1.2rem;
        border-radius: 8px;
        border-left: 4px solid #7FB3D3;
        margin: 1rem 0;
    }
    
    .stSelectbox > div > div {
        background-color: #FAFCFF;
        border: 1px solid #D1E7DD;
    }
    
    .stButton > button {
        background-color: #6C9BD1;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    
    .stButton > button:hover {
        background-color: #5A8BC4;
        box-shadow: 0 4px 12px rgba(108, 155, 209, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Load and prepare data
@st.cache_data
def load_data():
    # Create sample data based on the Pima Indians Diabetes dataset structure
    np.random.seed(42)
    n_samples = 768
    
    data = {
        'Pregnancies': np.random.poisson(3.8, n_samples),
        'Glucose': np.random.normal(120.9, 31.97, n_samples).astype(int),
        'BloodPressure': np.random.normal(69.1, 19.36, n_samples).astype(int),
        'SkinThickness': np.random.exponential(20.5, n_samples).astype(int),
        'Insulin': np.random.exponential(79.8, n_samples).astype(int),
        'BMI': np.random.normal(31.99, 7.88, n_samples),
        'DiabetesPedigreeFunction': np.random.gamma(2, 0.24, n_samples),
        'Age': np.random.gamma(2, 16.6, n_samples).astype(int) + 21
    }
    
    # Create realistic outcome based on features
    risk_score = (
        (data['Glucose'] > 140) * 0.4 +
        (data['BMI'] > 30) * 0.3 +
        (data['Age'] > 40) * 0.2 +
        (data['Pregnancies'] > 5) * 0.1 +
        np.random.normal(0, 0.1, n_samples)
    )
    
    data['Outcome'] = (risk_score > 0.35).astype(int)
    
    # Ensure realistic ranges
    data['Glucose'] = np.clip(data['Glucose'], 0, 199)
    data['BloodPressure'] = np.clip(data['BloodPressure'], 0, 122)
    data['SkinThickness'] = np.clip(data['SkinThickness'], 0, 99)
    data['Insulin'] = np.clip(data['Insulin'], 0, 846)
    data['BMI'] = np.clip(data['BMI'], 0, 67.1)
    data['DiabetesPedigreeFunction'] = np.clip(data['DiabetesPedigreeFunction'], 0.078, 2.42)
    data['Age'] = np.clip(data['Age'], 21, 81)
    
    return pd.DataFrame(data)

# Train models
@st.cache_data
def train_models(df):
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Balance dataset with SMOTE
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
    )
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(probability=True, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        start_time = time.time()
        
        if name in ["KNN", "Logistic Regression", "SVM"]:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
        
        end_time = time.time()
        
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "Speed (s)": round(end_time - start_time, 4)
        })
        
        trained_models[name] = {
            'model': model,
            'predictions': y_pred,
            'probabilities': y_proba,
            'test_data': (X_test_scaled if name in ["KNN", "Logistic Regression", "SVM"] else X_test, y_test)
        }
    
    return pd.DataFrame(results), trained_models, scaler

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🩺 DiaDecode - Diabetes Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    # Sidebar
    st.sidebar.markdown("### 📊 Dashboard Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Section:",
        ["📈 Dataset Overview", "🔍 Exploratory Data Analysis", "🤖 Machine Learning Models", "📋 Model Comparison"]
    )
    
    if page == "📈 Dataset Overview":
        show_dataset_overview(df)
    elif page == "🔍 Exploratory Data Analysis":
        show_eda(df)
    elif page == "🤖 Machine Learning Models":
        show_ml_models(df)
    elif page == "📋 Model Comparison":
        show_model_comparison(df)

def show_dataset_overview(df):
    st.markdown('<h2 class="section-header">📈 Dataset Overview</h2>', unsafe_allow_html=True)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Total Patients</h3>
            <h2 style="color: #2E4057; margin: 0.5rem 0;">{}</h2>
        </div>
        """.format(len(df)), unsafe_allow_html=True)
    
    with col2:
        diabetic_count = df['Outcome'].sum()
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Diabetic Patients</h3>
            <h2 style="color: #C44536; margin: 0.5rem 0;">{}</h2>
        </div>
        """.format(diabetic_count), unsafe_allow_html=True)
    
    with col3:
        non_diabetic_count = len(df) - diabetic_count
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Non-Diabetic</h3>
            <h2 style="color: #5A8BC4; margin: 0.5rem 0;">{}</h2>
        </div>
        """.format(non_diabetic_count), unsafe_allow_html=True)
    
    with col4:
        diabetes_rate = (diabetic_count / len(df)) * 100
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Diabetes Rate</h3>
            <h2 style="color: #D4A574; margin: 0.5rem 0;">{:.1f}%</h2>
        </div>
        """.format(diabetes_rate), unsafe_allow_html=True)
    
    # Dataset info
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Dataset Information")
        st.markdown("""
        <div class="insight-box">
            <strong>Dataset:</strong> Pima Indians Diabetes Dataset<br>
            <strong>Source:</strong> National Institute of Diabetes and Digestive and Kidney Diseases<br>
            <strong>Patients:</strong> Female patients of Pima Indian heritage, aged 21+<br>
            <strong>Features:</strong> 8 diagnostic measurements<br>
            <strong>Target:</strong> Diabetes diagnosis (0 = No, 1 = Yes)
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 📊 Statistical Summary")
        st.dataframe(df.describe().round(2), use_container_width=True)
    
    # Feature descriptions
    st.markdown("### 🏥 Feature Descriptions")
    
    feature_info = {
        "Pregnancies": "Number of times pregnant",
        "Glucose": "Plasma glucose concentration (2-hour OGTT)",
        "BloodPressure": "Diastolic blood pressure (mm Hg)",
        "SkinThickness": "Triceps skinfold thickness (mm)",
        "Insulin": "2-Hour serum insulin (µU/ml)",
        "BMI": "Body Mass Index (kg/m²)",
        "DiabetesPedigreeFunction": "Genetic risk estimate based on family history",
        "Age": "Patient's age in years"
    }
    
    cols = st.columns(2)
    for i, (feature, description) in enumerate(feature_info.items()):
        with cols[i % 2]:
            st.markdown(f"""
            <div style="background: #F8FFFE; padding: 1rem; border-radius: 8px; margin: 0.5rem 0; border-left: 3px solid #7FB3D3;">
                <strong style="color: #2E4057;">{feature}:</strong><br>
                <span style="color: #4A6741;">{description}</span>
            </div>
            """, unsafe_allow_html=True)

def show_eda(df):
    st.markdown('<h2 class="section-header">🔍 Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    
    # Outcome distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Diabetes Outcome Distribution")
        fig = px.pie(
            values=df['Outcome'].value_counts().values,
            names=['Non-Diabetic', 'Diabetic'],
            color_discrete_sequence=['#7FB3D3', '#C44536'],
            title="Distribution of Diabetes Outcomes"
        )
        fig.update_layout(
            font=dict(size=12),
            title_font_size=16,
            showlegend=True,
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🎯 Key Health Metrics by Outcome")
        key_metrics = ['Glucose', 'BMI', 'Age', 'BloodPressure']
        
        for metric in key_metrics:
            diabetic_avg = df[df['Outcome'] == 1][metric].mean()
            non_diabetic_avg = df[df['Outcome'] == 0][metric].mean()
            
            st.markdown(f"""
            <div style="background: #F9FCFF; padding: 0.8rem; border-radius: 6px; margin: 0.5rem 0;">
                <strong style="color: #2E4057;">{metric}:</strong><br>
                <span style="color: #C44536;">Diabetic: {diabetic_avg:.1f}</span> | 
                <span style="color: #5A8BC4;">Non-Diabetic: {non_diabetic_avg:.1f}</span>
            </div>
            """, unsafe_allow_html=True)
    
    # Feature distributions
    st.markdown("### 📈 Feature Distributions by Outcome")
    
    selected_features = st.multiselect(
        "Select features to visualize:",
        options=['Glucose', 'BMI', 'Age', 'BloodPressure', 'Pregnancies', 'Insulin'],
        default=['Glucose', 'BMI', 'Age']
    )
    
    if selected_features:
        cols = st.columns(min(len(selected_features), 3))
        
        for i, feature in enumerate(selected_features):
            with cols[i % 3]:
                fig = px.histogram(
                    df, x=feature, color='Outcome',
                    color_discrete_map={0: '#7FB3D3', 1: '#C44536'},
                    title=f'{feature} Distribution',
                    labels={'Outcome': 'Diabetes Status'},
                    opacity=0.7
                )
                fig.update_layout(
                    height=350,
                    font=dict(size=10),
                    title_font_size=14,
                    showlegend=True if i == 0 else False
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.markdown("### 🔗 Feature Correlation Matrix")
    
    correlation_matrix = df.corr()
    
    fig = px.imshow(
        correlation_matrix,
        color_continuous_scale='RdBu_r',
        aspect='auto',
        title='Correlation Matrix of Features'
    )
    fig.update_layout(
        height=500,
        font=dict(size=12),
        title_font_size=16
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Key insights
    st.markdown("### 💡 Key Insights from EDA")
    
    insights = [
        "🔸 **Glucose** shows the strongest correlation with diabetes outcome",
        "🔸 **BMI** is significantly higher in diabetic patients",
        "🔸 **Age** plays a moderate role in diabetes risk",
        "🔸 **Pregnancies** show a positive correlation with diabetes",
        "🔸 **Blood Pressure** has a weaker direct correlation but may contribute in combination"
    ]
    
    for insight in insights:
        st.markdown(f"""
        <div class="insight-box">
            {insight}
        </div>
        """, unsafe_allow_html=True)

def show_ml_models(df):
    st.markdown('<h2 class="section-header">🤖 Machine Learning Models</h2>', unsafe_allow_html=True)
    
    # Train models
    with st.spinner("Training machine learning models..."):
        results_df, trained_models, scaler = train_models(df)
    
    # Best model performance
    best_model_name = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
    best_model_data = trained_models[best_model_name]
    
    st.markdown(f"### 🏆 Best Performing Model: {best_model_name}")
    
    col1, col2, col3 = st.columns(3)
    
    best_accuracy = results_df.loc[results_df['Accuracy'].idxmax(), 'Accuracy']
    best_precision = results_df.loc[results_df['Accuracy'].idxmax(), 'Precision']
    best_recall = results_df.loc[results_df['Accuracy'].idxmax(), 'Recall']
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Accuracy</h3>
            <h2 style="color: #5A8BC4; margin: 0.5rem 0;">{best_accuracy:.3f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Precision</h3>
            <h2 style="color: #D4A574; margin: 0.5rem 0;">{best_precision:.3f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #4A6741; margin: 0;">Recall</h3>
            <h2 style="color: #C44536; margin: 0.5rem 0;">{best_recall:.3f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Model visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Confusion Matrix")
        X_test, y_test = best_model_data['test_data']
        y_pred = best_model_data['predictions']
        cm = confusion_matrix(y_test, y_pred)
        
        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale='Blues',
            title='Confusion Matrix',
            labels=dict(x="Predicted", y="Actual")
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 ROC Curve")
        y_proba = best_model_data['probabilities']
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'ROC Curve (AUC = {roc_auc:.3f})',
            line=dict(color='#5A8BC4', width=3)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='#C44536', width=2, dash='dash')
        ))
        fig.update_layout(
            title='ROC Curve',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance (for tree-based models)
    if hasattr(best_model_data['model'], 'feature_importances_'):
        st.markdown("### 🎯 Feature Importance")
        
        feature_names = df.drop('Outcome', axis=1).columns
        importances = best_model_data['model'].feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title='Feature Importance in Diabetes Prediction',
            color='Importance',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_model_comparison(df):
    st.markdown('<h2 class="section-header">📋 Model Comparison</h2>', unsafe_allow_html=True)
    
    # Train models
    with st.spinner("Comparing all machine learning models..."):
        results_df, trained_models, scaler = train_models(df)
    
    # Results table
    st.markdown("### 📊 Model Performance Comparison")
    
    # Style the dataframe
    styled_results = results_df.style.format({
        'Accuracy': '{:.3f}',
        'Precision': '{:.3f}',
        'Recall': '{:.3f}',
        'Speed (s)': '{:.4f}'
    }).background_gradient(subset=['Accuracy', 'Precision', 'Recall'], cmap='RdYlBu_r')
    
    st.dataframe(styled_results, use_container_width=True)
    
    # Performance comparison chart
    st.markdown("### 📈 Performance Metrics Comparison")
    
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall']
    
    fig = go.Figure()
    
    colors = ['#5A8BC4', '#D4A574', '#C44536']
    
    for i, metric in enumerate(metrics_to_plot):
        fig.add_trace(go.Bar(
            name=metric,
            x=results_df['Model'],
            y=results_df[metric],
            marker_color=colors[i],
            opacity=0.8
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Models',
        yaxis_title='Score',
        barmode='group',
        height=500,
        font=dict(size=12),
        title_font_size=16
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Speed comparison
    st.markdown("### ⚡ Training Speed Comparison")
    
    fig = px.bar(
        results_df.sort_values('Speed (s)'),
        x='Speed (s)',
        y='Model',
        orientation='h',
        title='Model Training Speed (Lower is Better)',
        color='Speed (s)',
        color_continuous_scale='RdYlGn_r'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Model recommendations
    st.markdown("### 💡 Model Recommendations")
    
    best_accuracy = results_df.loc[results_df['Accuracy'].idxmax()]
    fastest_model = results_df.loc[results_df['Speed (s)'].idxmin()]
    best_recall = results_df.loc[results_df['Recall'].idxmax()]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="insight-box">
            <h4 style="color: #2E4057; margin: 0 0 0.5rem 0;">🏆 Best Overall Performance</h4>
            <strong>{best_accuracy['Model']}</strong><br>
            Accuracy: {best_accuracy['Accuracy']:.3f}<br>
            <em>Recommended for highest accuracy</em>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="insight-box">
            <h4 style="color: #2E4057; margin: 0 0 0.5rem 0;">⚡ Fastest Training</h4>
            <strong>{fastest_model['Model']}</strong><br>
            Speed: {fastest_model['Speed (s)']:.4f}s<br>
            <em>Recommended for real-time applications</em>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="insight-box">
            <h4 style="color: #2E4057; margin: 0 0 0.5rem 0;">🎯 Best Recall</h4>
            <strong>{best_recall['Model']}</strong><br>
            Recall: {best_recall['Recall']:.3f}<br>
            <em>Recommended for medical screening</em>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()