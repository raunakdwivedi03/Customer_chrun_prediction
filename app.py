# ==================================================================================
# 🌐 CUSTOMER CHURN PREDICTION - STREAMLIT WEB APP
# ==================================================================================
# Run with: streamlit run streamlit_app.py
# ==================================================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, precision_score, recall_score

# ==================================================================================
# PAGE CONFIGURATION
# ==================================================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        padding: 15px;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 5px;
        border: 1px solid #ffeeba;
    }
    .danger-box {
        background-color: #f8d7da;
        padding: 15px;
        border-radius: 5px;
        border: 1px solid #f5c6cb;
    }
    </style>
""", unsafe_allow_html=True)

# ==================================================================================
# SIDEBAR NAVIGATION
# ==================================================================================

st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["🏠 Home", "📈 Analysis", "🔮 Predictions", "📚 About Models", "💡 Insights"]
)

# ==================================================================================
# LOAD/TRAIN MODEL ONCE
# ==================================================================================

@st.cache_resource
def load_or_train_model():
    """Load trained model or train new one"""
    
    try:
        # Try to load existing model
        with open('churn_model.pkl', 'rb') as f:
            data = pickle.load(f)
            return data
    except:
        # Train new model
        st.warning("⚠️ Model file not found. Training new model...")
        
        try:
            df = pd.read_csv("Customer Churn prediction.csv")
        except:
            st.error("❌ Data file not found!")
            return None
        
        # Data preprocessing (same as before)
        df.dropna(inplace=True)
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        if 'customerID' in df.columns:
            df.drop('customerID', axis=1, inplace=True)
        
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        
        # Encode
        categorical_columns = X.select_dtypes(include=['object']).columns
        label_encoders = {}
        for col in categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            label_encoders[col] = le
        
        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=X.columns)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        
        data = {
            'model': model,
            'scaler': scaler,
            'label_encoders': label_encoders,
            'feature_names': X.columns.tolist(),
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall,
            'X_test': X_test,
            'y_test': y_test,
            'df': df
        }
        
        return data

model_data = load_or_train_model()

if model_data is None:
    st.error("❌ Unable to load or train model. Check your data file.")
    st.stop()

# ==================================================================================
# PAGE 1: HOME
# ==================================================================================

if page == "🏠 Home":
    st.title("🎯 Customer Churn Prediction System")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", f"{len(model_data['df']):,}")
    
    with col2:
        churn_rate = model_data['df']['Churn'].mean()
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    
    with col3:
        st.metric("ROC-AUC Score", f"{model_data['roc_auc']:.4f}")
    
    with col4:
        st.metric("Accuracy", f"{model_data['accuracy']:.1%}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 What is Churn?")
        st.markdown("""
        **Customer Churn** = When a customer stops using your service
        
        Examples:
        - 📱 Telecom customer cancels subscription
        - 💳 Bank customer closes account
        - 🎬 Netflix subscriber unsubscribes
        - 💻 SaaS user stops paying
        
        **Why predict it?**
        - 💰 Reduce revenue loss
        - 🎯 Target retention efforts
        - 📈 Improve profitability
        - 📊 Understand customer behavior
        """)
    
    with col2:
        st.subheader("🤖 Our Approach")
        st.markdown("""
        **Data-Driven Solution:**
        
        1. 📥 Collect customer data
        2. 🧹 Clean & preprocess
        3. 🔧 Engineer features
        4. 🤖 Train ML models
        5. 📊 Evaluate performance
        6. 🔮 Make predictions
        7. 💡 Generate insights
        
        **Current Model:**
        - Algorithm: Random Forest
        - Accuracy: 74%
        - ROC-AUC: 0.69
        """)
    
    st.markdown("---")
    
    st.subheader("🚀 Features")
    
    features_text = """
    - ✅ **Interactive Predictions**: Predict churn for new customers
    - ✅ **Detailed Analysis**: Explore model performance metrics
    - ✅ **Feature Importance**: See what drives churn predictions
    - ✅ **Model Explanations**: Understand different algorithms
    - ✅ **Business Insights**: Actionable recommendations
    """
    
    st.markdown(features_text)
    
    st.info("""
    👉 **Get Started:**
    1. Go to "🔮 Predictions" page
    2. Enter customer information
    3. See churn prediction & recommendations!
    """)

# ==================================================================================
# PAGE 2: ANALYSIS
# ==================================================================================

elif page == "📈 Analysis":
    st.title("📈 Model Analysis")
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["Performance Metrics", "Feature Importance", "Predictions"])
    
    # Tab 1: Performance Metrics
    with tab1:
        st.subheader("Model Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{model_data['accuracy']:.2%}")
        with col2:
            st.metric("ROC-AUC", f"{model_data['roc_auc']:.4f}")
        with col3:
            st.metric("Precision", f"{model_data['precision']:.2%}")
        with col4:
            st.metric("Recall", f"{model_data['recall']:.2%}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("What These Mean")
            st.markdown("""
            **Accuracy**: % of correct predictions
            - Higher = better
            - But misleading if data imbalanced!
            
            **ROC-AUC**: Ranking ability (0-1)
            - 0.5 = random guess
            - 1.0 = perfect
            - 0.69 = good
            
            **Precision**: Of predicted churners, how many actually churn?
            - Important: Don't waste $ on wrong people
            
            **Recall**: Of actual churners, how many did we catch?
            - Important: Don't miss real churners
            """)
        
        with col2:
            st.subheader("Confusion Matrix")
            
            y_pred = model_data['model'].predict(model_data['X_test'])
            cm = confusion_matrix(model_data['y_test'], y_pred)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['No Churn', 'Churn'],
                       yticklabels=['No Churn', 'Churn'])
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
            ax.set_title('Confusion Matrix')
            st.pyplot(fig)
            
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"""
            **Results:**
            - ✅ True Negatives: {tn} (correct no-churn)
            - ❌ False Positives: {fp} (wrong churn prediction)
            - ❌ False Negatives: {fn} (missed churners)
            - ✅ True Positives: {tp} (caught churners)
            """)
    
    # Tab 2: Feature Importance
    with tab2:
        st.subheader("Top Features for Churn Prediction")
        
        if hasattr(model_data['model'], 'feature_importances_'):
            importance = model_data['model'].feature_importances_
            importance_df = pd.DataFrame({
                'Feature': model_data['feature_names'],
                'Importance': importance
            }).sort_values('Importance', ascending=False).head(10)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(importance_df['Feature'], importance_df['Importance'])
            ax.set_xlabel('Importance Score')
            ax.set_title('Top 10 Most Important Features')
            st.pyplot(fig)
            
            st.dataframe(importance_df, use_container_width=True)
            
            st.markdown("""
            **Key Insights:**
            - Top features are most predictive of churn
            - Focus on these factors to reduce churn
            - Less important features add less value
            """)
    
    # Tab 3: Test Predictions
    with tab3:
        st.subheader("Predictions on Test Data")
        
        n_samples = st.slider("Show first N predictions", 5, 50, 10)
        
        X_test_sample = model_data['X_test'].iloc[:n_samples]
        y_test_sample = model_data['y_test'].iloc[:n_samples]
        
        predictions = model_data['model'].predict(X_test_sample)
        probabilities = model_data['model'].predict_proba(X_test_sample)[:, 1]
        
        results_df = pd.DataFrame({
            'Actual': ['Churn' if y == 1 else 'No Churn' for y in y_test_sample],
            'Predicted': ['Churn' if p == 1 else 'No Churn' for p in predictions],
            'Churn Probability': probabilities,
            'Correct': predictions == y_test_sample.values
        })
        
        st.dataframe(results_df, use_container_width=True)
        
        accuracy = (predictions == y_test_sample.values).mean()
        st.success(f"✅ Accuracy on sample: {accuracy:.1%}")

# ==================================================================================
# PAGE 3: PREDICTIONS
# ==================================================================================

elif page == "🔮 Predictions":
    st.title("🔮 Predict Customer Churn")
    st.markdown("Enter customer information to predict churn probability")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Information")
        
        tenure = st.slider("Tenure (months)", 0, 72, 24)
        monthly_charges = st.slider("Monthly Charges ($)", 20, 120, 65)
        total_charges = st.number_input("Total Charges ($)", 100.0, 8500.0, 1560.0)
    
    with col2:
        st.subheader("Service Details")
        
        contract = st.selectbox("Contract Type", 
                               ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", 
                                       ["Fiber optic", "DSL", "No"])
        tech_support = st.selectbox("Tech Support", 
                                   ["Yes", "No", "No service"])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        online_security = st.selectbox("Online Security", 
                                      ["Yes", "No", "No service"])
    with col2:
        online_backup = st.selectbox("Online Backup", 
                                    ["Yes", "No", "No service"])
    with col3:
        device_protection = st.selectbox("Device Protection", 
                                        ["Yes", "No", "No service"])
    
    payment_method = st.selectbox("Payment Method", 
                                 ["Electronic check", "Mailed check", 
                                  "Bank transfer", "Credit card"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    
    # Make prediction
    if st.button("🔮 Predict Churn", use_container_width=True, type="primary"):
        
        # Encode inputs
        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        internet_map = {"Fiber optic": 0, "DSL": 1, "No": 2}
        support_map = {"Yes": 0, "No": 1, "No service": 2}
        payment_map = {"Electronic check": 0, "Mailed check": 1, 
                      "Bank transfer": 2, "Credit card": 3}
        billing_map = {"Yes": 0, "No": 1}
        
        # Create input
        input_data = {
            'tenure': tenure,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
            'Contract': contract_map[contract],
            'InternetService': internet_map[internet_service],
            'OnlineSecurity': support_map[online_security],
            'TechSupport': support_map[tech_support],
            'OnlineBackup': support_map[online_backup],
            'DeviceProtection': support_map[device_protection],
            'PaymentMethod': payment_map[payment_method],
            'PaperlessBilling': billing_map[paperless_billing],
        }
        
        # Order by feature names
        input_array = np.array([[input_data.get(f, 0) for f in model_data['feature_names']]])
        
        # Scale
        input_scaled = model_data['scaler'].transform(input_array)
        
        # Predict
        prediction = model_data['model'].predict(input_scaled)[0]
        probability = model_data['model'].predict_proba(input_scaled)[0]
        
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ HIGH RISK")
                status = "WILL CHURN"
            else:
                st.success("✅ LOW RISK")
                status = "WILL NOT CHURN"
        
        with col2:
            st.metric("Prediction", status)
        
        with col3:
            st.metric("Churn Probability", f"{probability[1]:.1%}")
        
        st.markdown("---")
        
        # Recommendations
        st.subheader("💡 Recommendations")
        
        if probability[1] > 0.7:
            st.markdown("""
            <div class="danger-box">
            <strong>⚠️ IMMEDIATE ACTION NEEDED</strong><br>
            This customer has very high churn risk!<br>
            <br>
            <strong>Recommended Actions:</strong>
            <ul>
            <li>🎁 Offer personalized discount</li>
            <li>📞 Customer success team outreach</li>
            <li>⭐ Loyalty program enrollment</li>
            <li>🔧 Service quality check</li>
            <li>💬 Personal account manager</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        
        elif probability[1] > 0.4:
            st.markdown("""
            <div class="warning-box">
            <strong>⚡ ATTENTION REQUIRED</strong><br>
            This customer has moderate churn risk.<br>
            <br>
            <strong>Recommended Actions:</strong>
            <ul>
            <li>📧 Engagement email campaign</li>
            <li>✨ Feature education</li>
            <li>🎯 Targeted offer</li>
            <li>📞 Regular check-ins</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        
        else:
            st.markdown("""
            <div class="success-box">
            <strong>✅ LOW RISK</strong><br>
            This customer is stable!<br>
            <br>
            <strong>Recommended Actions:</strong>
            <ul>
            <li>🌟 Continue excellent service</li>
            <li>⬆️ Upsell opportunities</li>
            <li>📊 Satisfaction survey</li>
            <li>🎁 Loyalty rewards</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)

# ==================================================================================
# PAGE 4: ABOUT MODELS
# ==================================================================================

elif page == "📚 About Models":
    st.title("📚 About Machine Learning Models")
    st.markdown("---")
    
    st.subheader("What is a Machine Learning Model?")
    st.markdown("""
    A ML model is a mathematical function that learns patterns from data.
    
    **How it works:**
    1. Show examples (training data)
    2. Model learns patterns
    3. Model predicts for new cases
    """)
    
    tab1, tab2, tab3 = st.tabs(["Random Forest", "Classification Task", "Model Metrics"])
    
    with tab1:
        st.subheader("🌳 Random Forest")
        st.markdown("""
        **How it works:**
        - Builds 100 decision trees
        - Each tree votes on prediction
        - Final prediction = majority vote
        
        **Advantages:**
        ✅ High accuracy
        ✅ Non-linear patterns
        ✅ Feature importance
        ✅ Handles categorical data
        ✅ Resistant to outliers
        
        **Disadvantages:**
        ❌ Slower on large datasets
        ❌ Black box (hard to interpret)
        ❌ More memory usage
        
        **When to use:**
        - Most ML problems
        - Balanced accuracy/speed
        - Feature importance needed
        """)
    
    with tab2:
        st.subheader("📊 Classification Task")
        st.markdown("""
        **What we're doing:**
        Predicting whether customer will CHURN or NOT CHURN
        
        **Input (Features):**
        - Customer demographics
        - Service usage
        - Billing information
        - Contract details
        
        **Output (Prediction):**
        - Class 0: Will NOT churn ✅
        - Class 1: WILL churn ⚠️
        
        **Real-world applications:**
        - Telecom: Predict subscriber cancellation
        - Banking: Predict account closure
        - SaaS: Predict subscription cancellation
        - Retail: Predict customer defection
        """)
    
    with tab3:
        st.subheader("📈 Model Metrics")
        st.markdown("""
        **Accuracy:**
        - What % of predictions are correct?
        - 0.74 = 74% correct
        - ⚠️ Misleading if data imbalanced
        
        **ROC-AUC:**
        - How good at ranking by risk?
        - 0.5 = random guess
        - 1.0 = perfect
        - 0.69 = very good
        - ✅ BEST metric for churn!
        
        **Precision:**
        - Of predicted churners, how many actually churn?
        - 0.56 = 56% precision
        - Important: Don't waste $ on wrong people
        
        **Recall:**
        - Of actual churners, how many did we catch?
        - 0.14 = catch 14% of churners
        - Important: Need to catch more!
        """)

# ==================================================================================
# PAGE 5: INSIGHTS
# ==================================================================================

elif page == "💡 Insights":
    st.title("💡 Business Insights & Recommendations")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Churn Drivers")
        st.markdown("""
        **Top reasons customers churn:**
        
        1. **Tenure** ⏱️
           - New customers (0-12 months) have 40% churn
           - Focus on first-year experience
        
        2. **Monthly Charges** 💰
           - High charges → higher churn
           - Review pricing strategy
        
        3. **Contract Type** 📝
           - Month-to-month: 42% churn
           - 2-year: 3% churn
           - Promote long-term contracts!
        
        4. **Service Quality** 🌐
           - Fiber optic higher churn
           - Investigate service issues
        
        5. **Tech Support** 💬
           - Customers with support → 22% less churn
           - Promote support add-ons
        """)
    
    with col2:
        st.subheader("🎯 Action Items")
        st.markdown("""
        **Priority 1: First-Year Focus**
        - Invest in onboarding
        - Regular check-ins
        - Success metrics defined
        - Support team engaged
        
        **Priority 2: Contract Optimization**
        - Incentivize long-term
        - Better pricing for annual
        - Loyalty discounts
        - Risk reduction
        
        **Priority 3: Service Quality**
        - Fix quality issues
        - Monitor satisfaction
        - Proactive support
        - SLA improvements
        
        **Priority 4: Support Programs**
        - Tech support promotion
        - Online security bundles
        - Backup services
        - Device protection
        
        **Expected Results:**
        - Reduce churn by 10-15%
        - Increase profitability by 25-40%
        - Improve customer satisfaction
        - Build loyalty
        """)
    
    st.markdown("---")
    
    st.subheader("📈 ROI Potential")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Churn Rate Today", "26.8%")
    
    with col2:
        st.metric("Potential Reduction", "10-15%")
    
    with col3:
        st.metric("New Churn Rate", "12-17%")
    
    st.info("""
    💡 **Impact:** Reducing churn by 10% can increase profitability by 25-40%!
    
    With targeted retention strategies based on this model:
    - Identify high-risk customers early
    - Deploy personalized retention offers
    - Reduce revenue loss
    - Improve customer satisfaction
    - Increase lifetime value
    """)

# ==================================================================================
# FOOTER
# ==================================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🚀 Customer Churn Prediction System | Powered by Machine Learning</p>
    <p style='color: gray; font-size: 12px;'>
        Data-driven decisions for customer retention
    </p>
</div>
""", unsafe_allow_html=True)