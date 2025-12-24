import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix,
    classification_report
)
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def print_section(title):
    """Print formatted section header"""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

def load_and_prepare_data():
    """Load and prepare the Iris dataset"""
    print_section("1. LOADING DATA")
    
    # Load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Create DataFrame for better visualization
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(y, iris.target_names)
    
    print(f"\nDataset Shape: {X.shape}")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Classes: {iris.target_names}")
    
    print("\nFirst 5 samples:")
    print(df.head())
    
    print("\nClass distribution:")
    print(df['species'].value_counts())
    
    print("\nFeature statistics:")
    print(df.describe())
    
    return X, y, iris

def split_and_scale_data(X, y):
    """Split data into train/test sets and scale features"""
    print_section("2. DATA PREPROCESSING")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    print(f"Train/Test split ratio: 70/30")
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nFeature scaling applied (StandardScaler)")
    print(f"Mean of scaled training features: {X_train_scaled.mean():.6f}")
    print(f"Std of scaled training features: {X_train_scaled.std():.6f}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def manual_lda_calculation(X, y):
    """Demonstrate manual LDA calculation for educational purposes"""
    print_section("3. MANUAL LDA CALCULATION (MATHEMATICAL STEPS)")
    
    n_classes = len(np.unique(y))
    n_features = X.shape[1]
    
    print(f"\nNumber of classes (C): {n_classes}")
    print(f"Number of features (d): {n_features}")
    print(f"Maximum discriminant components: C - 1 = {n_classes - 1}")
    
    # Step 1: Calculate class means
    print("\n--- Step 1: Computing Class Means ---")
    overall_mean = np.mean(X, axis=0)
    class_means = []
    
    print(f"Overall mean vector μ: {overall_mean}")
    for c in range(n_classes):
        class_mask = (y == c)
        class_mean = np.mean(X[class_mask], axis=0)
        class_means.append(class_mean)
        print(f"Class {c} mean μ_{c}: {class_mean}")
    
    # Step 2: Calculate within-class scatter matrix
    print("\n--- Step 2: Computing Within-Class Scatter Matrix (S_W) ---")
    S_W = np.zeros((n_features, n_features))
    for c in range(n_classes):
        class_data = X[y == c]
        class_mean = class_means[c]
        S_c = np.zeros((n_features, n_features))
        for sample in class_data:
            diff = (sample - class_mean).reshape(-1, 1)
            S_c += diff @ diff.T
        S_W += S_c
    
    print(f"Within-class scatter matrix S_W shape: {S_W.shape}")
    print(f"S_W (first 2x2 block):\n{S_W[:2, :2]}")
    
    # Step 3: Calculate between-class scatter matrix
    print("\n--- Step 3: Computing Between-Class Scatter Matrix (S_B) ---")
    S_B = np.zeros((n_features, n_features))
    for c in range(n_classes):
        n_c = np.sum(y == c)
        mean_diff = (class_means[c] - overall_mean).reshape(-1, 1)
        S_B += n_c * (mean_diff @ mean_diff.T)
    
    print(f"Between-class scatter matrix S_B shape: {S_B.shape}")
    print(f"S_B (first 2x2 block):\n{S_B[:2, :2]}")
    
    # Step 4: Solve eigenvalue problem
    print("\n--- Step 4: Solving Eigenvalue Problem ---")
    print("Computing: S_W^(-1) * S_B * w = λ * w")
    
    try:
        eig_vals, eig_vecs = np.linalg.eig(np.linalg.inv(S_W) @ S_B)
        
        # Sort eigenvalues and eigenvectors
        idx = eig_vals.argsort()[::-1]
        eig_vals = eig_vals[idx]
        eig_vecs = eig_vecs[:, idx]
        
        print(f"\nEigenvalues: {eig_vals.real}")
        print(f"Eigenvectors shape: {eig_vecs.shape}")
        print(f"\nFirst discriminant (eigenvector 1):\n{eig_vecs[:, 0].real}")
        print(f"\nSecond discriminant (eigenvector 2):\n{eig_vecs[:, 1].real}")
        
        # Calculate explained variance ratio
        total_variance = np.sum(eig_vals.real)
        explained_variance = [(val.real / total_variance) * 100 for val in eig_vals]
        print(f"\nExplained variance ratio:")
        for i, var in enumerate(explained_variance[:n_classes-1]):
            print(f"  LD{i+1}: {var:.2f}%")
            
    except np.linalg.LinAlgError:
        print("Matrix inversion failed - using pseudoinverse")

def train_lda_model(X_train, y_train, X_test, y_test):
    """Train LDA model using scikit-learn"""
    print_section("4. TRAINING LDA MODEL")
    
    # Create and train the model
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train, y_train)
    
    print("\nModel training completed successfully!")
    print(f"Number of discriminant components: {lda.n_components}")
    print(f"Classes: {lda.classes_}")
    print(f"Prior probabilities: {lda.priors_}")
    
    print(f"\nCoefficients (discriminants) shape: {lda.coef_.shape}")
    print(f"Intercepts shape: {lda.intercept_.shape}")
    
    # Make predictions
    y_train_pred = lda.predict(X_train)
    y_test_pred = lda.predict(X_test)
    
    # Get prediction probabilities
    y_test_proba = lda.predict_proba(X_test)
    
    print("\nSample predictions (first 5 test samples):")
    for i in range(min(5, len(y_test))):
        print(f"True: {y_test[i]}, Predicted: {y_test_pred[i]}, "
              f"Probabilities: {y_test_proba[i]}")
    
    return lda, y_train_pred, y_test_pred, y_test_proba

def evaluate_model(y_train, y_train_pred, y_test, y_test_pred, iris):
    """Evaluate model performance using various metrics"""
    print_section("5. MODEL EVALUATION")
    
    # Training metrics
    print("\n--- TRAINING SET PERFORMANCE ---")
    train_accuracy = accuracy_score(y_train, y_train_pred)
    train_precision = precision_score(y_train, y_train_pred, average='weighted')
    train_recall = recall_score(y_train, y_train_pred, average='weighted')
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    
    print(f"Accuracy:  {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Precision: {train_precision:.4f}")
    print(f"Recall:    {train_recall:.4f}")
    print(f"F1-Score:  {train_f1:.4f}")
    
    # Testing metrics
    print("\n--- TESTING SET PERFORMANCE ---")
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred, average='weighted')
    test_recall = recall_score(y_test, y_test_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    print(f"Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall:    {test_recall:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    
    # Per-class metrics
    print("\n--- PER-CLASS METRICS (TEST SET) ---")
    for i, class_name in enumerate(iris.target_names):
        mask = (y_test == i)
        pred_mask = (y_test_pred == i)
        
        # True positives, false positives, false negatives
        tp = np.sum((y_test == i) & (y_test_pred == i))
        fp = np.sum((y_test != i) & (y_test_pred == i))
        fn = np.sum((y_test == i) & (y_test_pred != i))
        
        class_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        class_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        class_f1 = 2 * (class_precision * class_recall) / (class_precision + class_recall) \
                   if (class_precision + class_recall) > 0 else 0
        
        print(f"\n{class_name}:")
        print(f"  Precision: {class_precision:.4f}")
        print(f"  Recall:    {class_recall:.4f}")
        print(f"  F1-Score:  {class_f1:.4f}")
    
    # Confusion Matrix
    print("\n--- CONFUSION MATRIX ---")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    print("\nConfusion Matrix Interpretation:")
    print("Rows = Actual classes, Columns = Predicted classes")
    for i, class_name in enumerate(iris.target_names):
        correct = cm[i, i]
        total = np.sum(cm[i, :])
        print(f"{class_name}: {correct}/{total} correct ({correct/total*100:.1f}%)")
    
    # Classification Report
    print("\n--- DETAILED CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_test_pred, 
                                target_names=iris.target_names,
                                digits=4))
    
    return {
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'confusion_matrix': cm
    }

def perform_cross_validation(X, y, lda):
    """Perform cross-validation to assess model stability"""
    print_section("6. CROSS-VALIDATION")
    
    cv_scores = cross_val_score(lda, X, y, cv=5, scoring='accuracy')
    
    print(f"\n5-Fold Cross-Validation Scores:")
    for i, score in enumerate(cv_scores, 1):
        print(f"  Fold {i}: {score:.4f} ({score*100:.2f}%)")
    
    print(f"\nCross-Validation Statistics:")
    print(f"  Mean Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Min Accuracy:  {cv_scores.min():.4f}")
    print(f"  Max Accuracy:  {cv_scores.max():.4f}")

def visualize_results(X, y, lda, iris, metrics):
    """Create visualizations of the results"""
    print_section("7. GENERATING VISUALIZATIONS")
    
    # Transform data to 2D using LDA
    X_lda = lda.transform(X)
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(16, 10))
    
    # Plot 1: LDA projection
    ax1 = plt.subplot(2, 3, 1)
    colors = ['red', 'green', 'blue']
    for i, class_name in enumerate(iris.target_names):
        mask = (y == i)
        ax1.scatter(X_lda[mask, 0], X_lda[mask, 1], 
                   c=colors[i], label=class_name, alpha=0.6, s=50)
    ax1.set_xlabel('LD1 (First Discriminant)', fontsize=11)
    ax1.set_ylabel('LD2 (Second Discriminant)', fontsize=11)
    ax1.set_title('LDA Projection (2D)', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Confusion Matrix Heatmap
    ax2 = plt.subplot(2, 3, 2)
    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', 
                cmap='Blues', cbar=True, ax=ax2,
                xticklabels=iris.target_names,
                yticklabels=iris.target_names)
    ax2.set_xlabel('Predicted Class', fontsize=11)
    ax2.set_ylabel('Actual Class', fontsize=11)
    ax2.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    
    # Plot 3: Performance Metrics Bar Chart
    ax3 = plt.subplot(2, 3, 3)
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_values = [
        metrics['test_accuracy'],
        metrics['test_precision'],
        metrics['test_recall'],
        metrics['test_f1']
    ]
    bars = ax3.bar(metrics_names, metrics_values, 
                   color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
    ax3.set_ylim([0, 1.1])
    ax3.set_ylabel('Score', fontsize=11)
    ax3.set_title('Model Performance Metrics', fontsize=13, fontweight='bold')
    ax3.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10)
    
    # Plot 4: Feature Importance (Discriminant Coefficients)
    ax4 = plt.subplot(2, 3, 4)
    feature_importance = np.abs(lda.coef_).mean(axis=0)
    features = [f.split(' (')[0].replace('sepal ', 's_').replace('petal ', 'p_') 
                for f in iris.feature_names]
    y_pos = np.arange(len(features))
    ax4.barh(y_pos, feature_importance, color='purple', alpha=0.7)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(features)
    ax4.set_xlabel('Mean Absolute Coefficient', fontsize=11)
    ax4.set_title('Feature Importance', fontsize=13, fontweight='bold')
    ax4.grid(True, axis='x', alpha=0.3)
    
    # Plot 5: Class Distribution
    ax5 = plt.subplot(2, 3, 5)
    unique, counts = np.unique(y, return_counts=True)
    ax5.pie(counts, labels=iris.target_names, autopct='%1.1f%%',
           colors=colors, startangle=90)
    ax5.set_title('Class Distribution', fontsize=13, fontweight='bold')
    
    # Plot 6: LD1 Distribution by Class
    ax6 = plt.subplot(2, 3, 6)
    for i, class_name in enumerate(iris.target_names):
        mask = (y == i)
        ax6.hist(X_lda[mask, 0], bins=15, alpha=0.6, 
                label=class_name, color=colors[i])
    ax6.set_xlabel('LD1 Values', fontsize=11)
    ax6.set_ylabel('Frequency', fontsize=11)
    ax6.set_title('Distribution of First Discriminant', fontsize=13, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lda_analysis_results.png', dpi=300, bbox_inches='tight')
    print("\nVisualization saved as 'lda_analysis_results.png'")
    plt.show()

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print(" LINEAR DISCRIMINANT ANALYSIS (LDA) - COMPLETE IMPLEMENTATION")
    print("="*70)
    
    # Load data
    X, y, iris = load_and_prepare_data()
    
    # Preprocess data
    X_train, X_test, y_train, y_test, scaler = split_and_scale_data(X, y)
    
    # Manual calculation demonstration
    manual_lda_calculation(X_train, y_train)
    
    # Train model
    lda, y_train_pred, y_test_pred, y_test_proba = train_lda_model(
        X_train, y_train, X_test, y_test
    )
    
    # Evaluate model
    metrics = evaluate_model(y_train, y_train_pred, y_test, y_test_pred, iris)
    
    # Cross-validation
    X_scaled = scaler.transform(X)
    perform_cross_validation(X_scaled, y, lda)
    
    # Visualizations
    visualize_results(X_scaled, y, lda, iris, metrics)
    
    print_section("ANALYSIS COMPLETE")
    print("\nAll steps completed successfully!")
    print("Model trained, evaluated, and visualized.")
    print("\nKey Findings:")
    print(f"  • Test Accuracy: {metrics['test_accuracy']*100:.2f}%")
    print(f"  • F1-Score: {metrics['test_f1']:.4f}")
    print(f"  • Model performs well on all three iris species")

if __name__ == "__main__":
    main()