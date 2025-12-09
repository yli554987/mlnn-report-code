import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.mixture import BayesianGaussianMixture
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_preprocess_data(filepath):
    """
    读取并预处理数据
    """
    # 读取数据，注意原始数据集通常是 tab 分隔，没有表头
    try:
        df = pd.read_csv(filepath, sep='\t', header=None, names=['label', 'message'])
    except FileNotFoundError:
        print(f"错误：找不到文件 {filepath}。请确保文件在当前目录下。")
        return None, None, None

    print(f"数据加载成功，共 {len(df)} 条记录。")
    print("数据示例：")
    print(df.head())

    # 1. 文本向量化 (TF-IDF)
    # 去除停用词，限制最大特征数以减少计算量
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_tfidf = vectorizer.fit_transform(df['message'])

    # 2. 降维 (SVD/LSA)
    # 变分高斯混合模型(VBGMM)在处理高维稀疏矩阵时效率较低且不稳定
    # 因此我们使用 SVD 将维度降低到 100 维的稠密向量
    n_components = 100
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_dense = svd.fit_transform(X_tfidf)
    
    print(f"文本向量化及降维完成。特征维度: {X_dense.shape}")

    # 标签编码: spam=1, ham=0
    y = df['label'].map({'spam': 1, 'ham': 0}).values

    return X_dense, y, df['label'].unique()

def train_variational_bayes_models(X_train, y_train):
    """
    利用变分贝叶斯高斯混合模型 (VBGMM) 分别为两类数据建模
    """
    print("\n开始训练变分贝叶斯模型 (VBGMM)...")
    
    # 分离两类数据
    X_train_spam = X_train[y_train == 1]
    X_train_ham = X_train[y_train == 0]

    # 定义变分高斯混合模型
    # weight_concentration_prior_type='dirichlet_process' 对应于无限混合模型(DP-GMM)的变分近似
    bgmm_spam = BayesianGaussianMixture(
        n_components=5, # 假设垃圾邮件有5个潜在的主题/簇
        covariance_type='full',
        weight_concentration_prior_type='dirichlet_process',
        random_state=42,
        max_iter=200
    )

    bgmm_ham = BayesianGaussianMixture(
        n_components=5, # 假设正常邮件有5个潜在的主题/簇
        covariance_type='full',
        weight_concentration_prior_type='dirichlet_process',
        random_state=42,
        max_iter=200
    )

    # 拟合模型
    bgmm_spam.fit(X_train_spam)
    bgmm_ham.fit(X_train_ham)
    
    print("模型训练完成。")
    return bgmm_spam, bgmm_ham

def predict_vb_classifier(bgmm_spam, bgmm_ham, X):
    """
    预测函数：比较样本在两个模型下的加权对数概率（近似 Evidence Lower Bound）
    """
    # score_samples 返回的是样本的加权对数概率 (weighted log probabilities)
    # 这可以看作是样本属于该分布的“得分”
    log_prob_spam = bgmm_spam.score_samples(X)
    log_prob_ham = bgmm_ham.score_samples(X)
    
    # 贝叶斯决策：选择对数概率更大的类别
    # 如果 P(Data|Spam) > P(Data|Ham)，则判定为 Spam
    predictions = np.where(log_prob_spam > log_prob_ham, 1, 0)
    
    return predictions

# ================= 主程序 =================
if __name__ == "__main__":
    # 文件名
    filename = '/Users/liyang/VScodeProjects/mlnn/SMSSpamCollection.csv' # 或者是 'SMSSpamCollection' (如果无后缀)
    
    # 1. 加载数据
    X, y, classes = load_and_preprocess_data(filename)
    
    if X is not None:
        # 2. 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

        # 3. 训练模型 (基于变分推断的生成式分类器)
        model_spam, model_ham = train_variational_bayes_models(X_train, y_train)

        # 4. 预测
        y_pred = predict_vb_classifier(model_spam, model_ham, X_test)

        # 5. 评估结果
        print("\n" + "="*30)
        print("分类评估报告")
        print("="*30)
        print(classification_report(y_test, y_pred, target_names=['Ham (Normal)', 'Spam']))
        
        acc = accuracy_score(y_test, y_pred)
        print(f"总体准确率: {acc:.4f}")

        # 绘制混淆矩阵
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Predicted Ham', 'Predicted Spam'],
                    yticklabels=['Actual Ham', 'Actual Spam'])
        plt.title('Confusion Matrix - Variational Bayes Classifier')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
