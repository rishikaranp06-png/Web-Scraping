# Project Report: Iris Flower Classification

## 1. Project Title
**Iris Flower Species Classification Using Machine Learning**

## 2. Objective
The primary objective of this project is to build a robust Machine Learning pipeline that can accurately classify Iris flowers into their respective species (*Setosa, Versicolor, and Virginica*) based on their physical morphological features. This project serves as a comprehensive demonstration of the end-to-end data science lifecycle, encompassing data ingestion, exploratory data analysis, preprocessing, model training, evaluation, comparison, and deployment readiness via model persistence.

## 3. Dataset Description
The project utilizes the classic **Iris Dataset**, originally introduced by the British statistician and biologist Ronald Fisher in 1936.
- **Source**: Scikit-learn built-in datasets (`sklearn.datasets.load_iris`).
- **Total Samples**: 150 instances (50 instances for each of the 3 classes).
- **Features (Input Variables)**: 4 continuous numeric features measured in centimeters (cm):
  1. Sepal Length
  2. Sepal Width
  3. Petal Length
  4. Petal Width
- **Target Variable (Output)**: Species of the Iris flower.
  1. *Iris Setosa*
  2. *Iris Versicolor*
  3. *Iris Virginica*

## 4. Technologies Used
- **Programming Language**: Python 3.12
- **Data Manipulation & Analysis**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Machine Learning Framework**: Scikit-learn (sklearn)
- **Model Serialization**: Joblib

## 5. Workflow
The project follows a structured data science methodology:
1. **Data Loading (`load_data.py`)**: Importing the dataset and structuring it into a Pandas DataFrame for easy manipulation.
2. **Exploratory Data Analysis (`eda_iris.py`)**: Generating statistical summaries and visualizations (pairplots, histograms, boxplots, correlation matrices) to understand feature distributions and class separability.
3. **Data Preprocessing (`preprocess_iris.py`)**: Encoding the categorical target variables, performing a stratified 80/20 train-test split, and scaling the numerical features using `StandardScaler` to ensure uniform feature contribution.
4. **Model Training (`train_random_forest.py`)**: Training a primary classification model on the processed training data.
5. **Model Evaluation (`evaluate_model.py`)**: Testing the model on unseen data and computing comprehensive performance metrics.
6. **Model Comparison (`compare_models.py`)**: Training multiple distinct algorithms and comparing their performance to identify the optimal approach.
7. **Model Deployment Readiness (`save_and_load_model.py` & `predict_new_flower.py`)**: Serializing the trained model and scaler to disk for future use, alongside an interactive script allowing users to input raw measurements and receive live predictions.

## 6. Machine Learning Algorithms
While the primary algorithm implemented and deeply analyzed was the **Random Forest Classifier**, a comprehensive comparison was conducted against several other standard algorithms:
- **Support Vector Machine (SVM)** (Highest Performance)
- **Naive Bayes (Gaussian)**
- **Logistic Regression**
- **Decision Tree Classifier**
- **K-Nearest Neighbors (KNN)**
- **Random Forest Classifier**

The Random Forest was initially selected for its robustness against overfitting, lack of necessity for extensive feature scaling, and its ability to provide inherent feature importance scores. Feature importance analysis revealed that **Petal Width (43.7%)** and **Petal Length (43.1%)** were overwhelmingly the most critical predictors, validating observations made during the EDA phase.

## 7. Results & Accuracy
The models were evaluated using a strict 20% hold-out test set (30 samples).

### Primary Model Metrics (Random Forest)
- **Accuracy**: 90.00%
- **Precision (Macro Avg)**: 90.24%
- **Recall (Macro Avg)**: 90.00%
- **F1-Score (Macro Avg)**: 89.97%
- **Analysis**: The model perfectly identified *Setosa* instances (100% precision/recall). The only misclassifications occurred in the boundary region between *Versicolor* and *Virginica*, which inherently overlap in feature space.

### Comparative Algorithm Performance
During the extended model comparison, **Support Vector Machine (SVM)** and **Naive Bayes** achieved the highest accuracy on this specific dataset split:
- **SVM Accuracy**: 96.67%
- **SVM F1-Score**: 96.66%

SVM's ability to maximize the margin between classes using a non-linear (RBF) kernel allowed it to optimally draw the decision boundary through the dense *Versicolor-Virginica* overlap area.

## 8. Future Improvements
While the current pipeline is highly effective, several enhancements could be implemented in future iterations:
1. **Hyperparameter Tuning**: Implementing `GridSearchCV` or `RandomizedSearchCV` to optimize the parameters (e.g., number of estimators, max depth, kernel parameters) for the chosen models.
2. **Web Application Interface**: Developing a frontend interface using Flask, FastAPI, or Gradio to allow end-users to interact with the prediction model via a web browser rather than a terminal.
3. **Cross-Validation**: Integrating K-Fold Cross-Validation during training to ensure the model's accuracy is stable regardless of how the training and testing sets are randomly split.

## 9. Conclusion
This project successfully demonstrates the construction of a complete machine learning pipeline for multi-class classification. By analyzing the Iris dataset, we proved that physical petal dimensions are highly reliable indicators of species. The project not only achieved a high classification accuracy (up to 96.67% using SVM) but also implemented software engineering best practices by saving the trained model and scaling components for modular, production-ready inference.
