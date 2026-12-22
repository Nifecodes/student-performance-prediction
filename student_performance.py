import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ============================================
# 1. DATA GENERATION (Sample Dataset)
# ============================================
def generate_sample_data(n_samples=1000):
    """
    Generate synthetic student performance data
    """
    data = {
        'student_id': range(1, n_samples + 1),
        'age': np.random.randint(15, 25, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'parental_education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
        'study_hours_per_week': np.random.randint(0, 40, n_samples),
        'attendance_percentage': np.random.uniform(40, 100, n_samples),
        'previous_grade': np.random.uniform(40, 100, n_samples),
        'assignments_completed': np.random.randint(0, 20, n_samples),
        'participation_score': np.random.uniform(0, 10, n_samples),
        'internet_access': np.random.choice(['Yes', 'No'], n_samples),
        'family_support': np.random.choice(['Low', 'Medium', 'High'], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variable (final grade) based on features with some noise
    family_support_factor = df['family_support'].map({'Low': -3, 'Medium': 0, 'High': 4})
    internet_factor = df['internet_access'].map({'No': -2, 'Yes': 2})

    df['final_grade'] = (
        df['previous_grade'] * 0.30 +
        df['study_hours_per_week'] * 0.78 +
        df['attendance_percentage'] * 0.28 +
        df['assignments_completed'] * 1.45 +
        df['participation_score'] * 1.85 +
        family_support_factor +
        internet_factor +
        np.random.normal(0, 4.5, n_samples)
    )
    
    # Normalize final grade to 0-100 range
    df['final_grade'] = np.clip(df['final_grade'], 0, 100)
    
    # Create classification target (Pass/Fail or Grade Categories)
    df['pass_fail'] = df['final_grade'].apply(lambda x: 'Pass' if x >= 50 else 'Fail')
    df['grade_category'] = pd.cut(df['final_grade'], 
                                   bins=[0, 50, 60, 70, 80, 100],
                                   labels=['F', 'D', 'C', 'B', 'A'])
    
    return df

# ============================================
# 2. DATA PREPROCESSING
# ============================================
def preprocess_data(df, target_type='classification'):
    """
    Preprocess the dataset: handle encoding, scaling, etc.
    """
    # Create a copy
    df_processed = df.copy()
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['gender', 'parental_education', 'internet_access', 'family_support']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col + '_encoded'] = le.fit_transform(df_processed[col])
        label_encoders[col] = le
    
    # Select features for modeling
    feature_cols = ['age', 'study_hours_per_week', 'attendance_percentage', 
                    'previous_grade', 'assignments_completed', 'participation_score',
                    'gender_encoded', 'parental_education_encoded', 
                    'internet_access_encoded', 'family_support_encoded']
    
    X = df_processed[feature_cols]
    
    # Select target based on type
    if target_type == 'classification':
        y = df_processed['pass_fail']
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)
    elif target_type == 'category':
        y = df_processed['grade_category']
        y = y.astype(str)
    elif target_type == 'regression':
        y = df_processed['final_grade']
    else:
        raise ValueError("target_type must be 'classification', 'category', or 'regression'")
    
    return X, y, feature_cols, label_encoders

# ============================================
# 3. MODEL TRAINING AND EVALUATION
# ============================================
def train_classification_models(X_train, X_test, y_train, y_test):
    """
    Train multiple classification models and compare performance
    """
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    
    results = {}
    
    print("=" * 60)
    print("CLASSIFICATION MODELS PERFORMANCE")
    print("=" * 60)
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'predictions': y_pred
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return results

def train_regression_models(X_train, X_test, y_train, y_test):
    """
    Train regression models to predict continuous grades
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    print("\n" + "=" * 60)
    print("REGRESSION MODELS PERFORMANCE")
    print("=" * 60)
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'rmse': rmse,
            'r2': r2,
            'predictions': y_pred
        }
        
        print(f"\n{name}:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R² Score: {r2:.4f}")
    
    return results

# ============================================
# 4. FEATURE IMPORTANCE ANALYSIS
# ============================================
def plot_feature_importance(model, feature_names, model_name):
    """
    Plot feature importance for tree-based models
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        sns.set_theme(style='whitegrid')
        plt.figure(figsize=(10, 6), facecolor='#f8fafc')
        plt.title(f'Feature Importance - {model_name}')
        colors = sns.color_palette('crest', len(importances))
        plt.bar(range(len(importances)), importances[indices], color=colors)
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.ylabel('Relative importance')
        plt.tight_layout()
        plt.show()

# ============================================
# 5. VISUALIZATION
# ============================================
def visualize_results(y_test, predictions, model_name):
    """
    Create visualizations for model results
    """
    # Confusion Matrix
    plt.figure(figsize=(8, 6), facecolor='#f8fafc')
    cm = confusion_matrix(y_test, predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='crest', cbar=False)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

# ============================================
# 6. MAIN EXECUTION
# ============================================
def main():
    print("Student Academic Performance Prediction System")
    print("=" * 60)
    
    # Generate sample data
    print("\n1. Generating sample student data...")
    df = generate_sample_data(n_samples=1000)
    print(f"Dataset shape: {df.shape}")
    print("\nFirst few rows:")
    print(df.head())
    
    # Data exploration
    print("\n2. Data Summary:")
    print(df.describe())
    
    # Preprocess data for classification
    print("\n3. Preprocessing data for classification...")
    X, y, feature_cols, label_encoders = preprocess_data(df, target_type='classification')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train classification models
    print("\n4. Training classification models...")
    classification_results = train_classification_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Find best classification model
    best_clf_name = max(classification_results, key=lambda x: classification_results[x]['accuracy'])
    print(f"\n5. Best Classification Model: {best_clf_name}")
    print(f"   Accuracy: {classification_results[best_clf_name]['accuracy']:.4f}")
    
    # Feature importance for Random Forest
    if 'Random Forest' in classification_results:
        rf_model = classification_results['Random Forest']['model']
        print("\n6. Feature Importance Analysis:")
        if hasattr(rf_model, 'feature_importances_'):
            importances = rf_model.feature_importances_
            for feat, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True):
                print(f"   {feat}: {imp:.4f}")
            plot_feature_importance(rf_model, feature_cols, 'Random Forest')

    visualize_results(
        y_test,
        classification_results[best_clf_name]['predictions'],
        best_clf_name
    )
    
    # Train regression models
    print("\n7. Training regression models for grade prediction...")
    X_reg, y_reg, _, _ = preprocess_data(df, target_type='regression')
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    regression_scaler = StandardScaler()
    X_train_reg_scaled = regression_scaler.fit_transform(X_train_reg)
    X_test_reg_scaled = regression_scaler.transform(X_test_reg)
    
    regression_results = train_regression_models(
        X_train_reg_scaled, X_test_reg_scaled, y_train_reg, y_test_reg
    )
    
    # Find best regression model
    best_reg_name = max(regression_results, key=lambda x: regression_results[x]['r2'])
    print(f"\n8. Best Regression Model: {best_reg_name}")
    print(f"   R² Score: {regression_results[best_reg_name]['r2']:.4f}")
    print(f"   RMSE: {regression_results[best_reg_name]['rmse']:.4f}")

    X_category, y_category, _, _ = preprocess_data(df, target_type='category')
    X_category_train, X_category_test, y_category_train, y_category_test = train_test_split(
        X_category, y_category, test_size=0.2, random_state=42, stratify=y_category
    )
    category_scaler = StandardScaler()
    X_category_train_scaled = category_scaler.fit_transform(X_category_train)
    X_category_test_scaled = category_scaler.transform(X_category_test)
    category_model = RandomForestClassifier(n_estimators=100, random_state=42)
    category_model.fit(X_category_train_scaled, y_category_train)
    category_accuracy = accuracy_score(
        y_category_test, category_model.predict(X_category_test_scaled)
    )
    print(f"\n9. Grade Category Model: Random Forest")
    print(f"   Accuracy: {category_accuracy:.4f}")

    app_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    app_classifier.fit(X_train_scaled, y_train)
    app_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    app_regressor.fit(
        scaler.transform(X_train_reg),
        y_train_reg
    )
    app_category_model = RandomForestClassifier(n_estimators=100, random_state=42)
    app_category_model.fit(scaler.transform(X_category_train), y_category_train)

    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump({
        'data': df,
        'features': X,
        'pass_fail': y,
        'final_grade': y_reg,
        'grade_category': y_category,
        'feature_cols': feature_cols,
        'encoders': label_encoders,
        'scaler': scaler,
        'classifier': app_classifier,
        'regressor': app_regressor,
        'category_classifier': app_category_model,
        'model_info': {
            'accuracy': round(accuracy_score(y_test, app_classifier.predict(X_test_scaled)) * 100, 1),
            'r2': round(r2_score(
                y_test_reg,
                app_regressor.predict(scaler.transform(X_test_reg))
            ), 3),
            'category_accuracy': round(category_accuracy * 100, 1),
            'samples': len(df),
            'importance': sorted(
                [{'feature': f, 'value': round(float(v), 4)}
                 for f, v in zip(feature_cols, app_classifier.feature_importances_)],
                key=lambda item: item['value'],
                reverse=True
            ),
        },
    }, os.path.join(model_dir, 'student_performance.joblib'))
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("=" * 60)
    
    return df, classification_results, regression_results

# Run the analysis
if __name__ == "__main__":
    df, clf_results, reg_results = main()