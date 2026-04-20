# ============================================================
# Supervised Learning — Iris Flower Classification
# Dataset: iris.data (in the supervised/ folder)
# Required packages: pip install pandas numpy matplotlib seaborn scikit-learn
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)


# ============================================================
# SECTION 1: Load and Explore the Dataset
# ============================================================

# Column names (the file has no header row)
columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

df = pd.read_csv('supervised/iris.data', header=None, names=columns)

# Drop any empty rows at the end of the file
df.dropna(inplace=True)

print('=== Iris Dataset Loaded ===')
print(f'\nShape: {df.shape}  (rows x columns)')
print(f'\nFirst 5 rows:\n{df.head()}')
print(f'\nClass labels (the TARGET we are predicting):\n{df["species"].value_counts()}')
print(f'\nStatistical Summary:\n{df.describe()}')
print(f'\nMissing values: {df.isnull().sum().sum()}')
print('\nThis is SUPERVISED LEARNING:')
print('  - Every row has a LABEL (species name)')
print('  - Algorithm learns the link between features and labels')


# ============================================================
# SECTION 2: Visualise the Dataset
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter — petal length vs petal width (best separating features)
colors = {'Iris-setosa': 'red', 'Iris-versicolor': 'blue', 'Iris-virginica': 'green'}
for species, group in df.groupby('species'):
    axes[0].scatter(group['petal_length'], group['petal_width'],
                    label=species, color=colors[species], alpha=0.7, s=60)
axes[0].set_xlabel('Petal Length (cm)', fontsize=12)
axes[0].set_ylabel('Petal Width (cm)', fontsize=12)
axes[0].set_title('Iris — Petal Features by Species\n(Labels shown in colour)', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Bar chart — class distribution
counts = df['species'].value_counts()
axes[1].bar(counts.index, counts.values,
            color=['red', 'blue', 'green'], alpha=0.7)
axes[1].set_xlabel('Species', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Class Distribution\n(Balanced — 50 samples each)', fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')
for i, (label, val) in enumerate(counts.items()):
    axes[1].text(i, val + 0.5, str(val), ha='center', fontweight='bold')

plt.suptitle('Iris Dataset — Supervised Learning Overview', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('supervised_iris_overview.png', dpi=150, bbox_inches='tight')
print('Graph saved: supervised_iris_overview.png')
plt.show()


# ============================================================
# SECTION 3: Prepare Features and Labels
# ============================================================

X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = df['species']

# Encode string labels to numbers (required by scikit-learn)
le = LabelEncoder()
y_encoded = le.fit_transform(y)
# 0 = Iris-setosa, 1 = Iris-versicolor, 2 = Iris-virginica

# Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print('\n=== Train / Test Split ===')
print(f'Training samples: {len(X_train)}  (80%)')
print(f'Testing  samples: {len(X_test)}   (20%)')
print('\nThe model ONLY trains on X_train.')
print('X_test is held back to fairly measure real performance.')


# ============================================================
# SECTION 4: Train Three Classifiers
# ============================================================

models = {
    'K-Nearest Neighbours (KNN)': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree':               DecisionTreeClassifier(random_state=42, max_depth=4),
    'Support Vector Machine (SVM)': SVC(kernel='rbf', random_state=42),
}

results = {}

print('\n=== Training and Evaluating Classifiers ===\n')
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    results[name] = {'model': model, 'predictions': y_pred, 'accuracy': acc}
    print(f'{name}')
    print(f'  Accuracy: {acc * 100:.1f}%')
    print(f'  Detailed Report:\n{classification_report(y_test, y_pred, target_names=le.classes_)}')


# ============================================================
# SECTION 5: Confusion Matrices for All Models
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)
    ax.set_title(f'{name}\nAccuracy: {res["accuracy"]*100:.1f}%', fontsize=10)
    ax.tick_params(axis='x', rotation=30)

plt.suptitle('Confusion Matrices — How Well Each Model Classified',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('supervised_confusion_matrices.png', dpi=150, bbox_inches='tight')
print('Graph saved: supervised_confusion_matrices.png')
plt.show()


# ============================================================
# SECTION 6: Compare Model Accuracies
# ============================================================

names     = list(results.keys())
accuracies = [res['accuracy'] * 100 for res in results.values()]
bar_colors = ['steelblue', 'darkorange', 'green']

plt.figure(figsize=(9, 5))
bars = plt.bar(names, accuracies, color=bar_colors, alpha=0.8, width=0.4)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.ylim(0, 110)
plt.title('Supervised Learning — Model Accuracy Comparison\n(Iris Dataset)', fontsize=13)
plt.grid(True, alpha=0.3, axis='y')

for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2.,
             bar.get_height() + 1,
             f'{acc:.1f}%',
             ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('supervised_accuracy_comparison.png', dpi=150, bbox_inches='tight')
print('Graph saved: supervised_accuracy_comparison.png')
plt.show()


# ============================================================
# SECTION 7: Visualise the Decision Tree
# ============================================================

dt_model = results['Decision Tree']['model']

plt.figure(figsize=(16, 7))
plot_tree(dt_model,
          feature_names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
          class_names=le.classes_,
          filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree — How the Model Makes Decisions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('supervised_decision_tree.png', dpi=150, bbox_inches='tight')
print('Graph saved: supervised_decision_tree.png')
plt.show()


# ============================================================
# SECTION 8: Make a New Prediction (Unseen Sample)
# ============================================================

# Predict the species of a brand new flower never seen before
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]],
                          columns=['sepal_length', 'sepal_width',
                                   'petal_length', 'petal_width'])

print('\n=== Predicting a Brand New Flower ===')
print(f'Measurements: sepal=5.1x3.5cm  petal=1.4x0.2cm')

for name, res in results.items():
    pred = le.inverse_transform(res['model'].predict(new_flower))[0]
    print(f'  {name}: -> {pred}')

print('\nSUPERVISED LEARNING confirmed!')
print('  Every sample had a label (species).')
print('  Models learned the pattern and can now classify new flowers.')
