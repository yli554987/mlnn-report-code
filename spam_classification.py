import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

class SpamClassifier:
    def __init__(self):
        self.vectorizer = CountVectorizer()
        self.classifier = MultinomialNB()
        
    def load_and_prepare_data(self, file_path):
        """
        加载和准备数据
        """
        def read_file_basic(filename):
            with open(filename, 'r', encoding='utf-8') as file:
                lines = file.readlines()
            
            result = []
            for line in lines:
                # 按制表符切分，并去除每行末尾的换行符
                words = line.strip().split('\t')
                result.append(words)
            
            return result

        # 使用示例
        data = read_file_basic(file_path)
        df = pd.DataFrame(data, columns=['label', 'message'])
        print("数据基本信息：")
        print(f"数据集形状: {df.shape}")
        print(f"\n前5行数据:")
        print(df.head())
        
        print(f"\n标签分布:")
        print(df['label'].value_counts())
        
        # 将标签转换为数值：ham->0, spam->1
        df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
        
        return df
    
    def preprocess_text(self, text):
        """
        简单的文本预处理（可选）
        在实际应用中可以进行更复杂的预处理
        """
        # 这里可以添加更复杂的文本预处理步骤
        # 如：转换为小写、去除标点、词干提取等
        return text.lower()
    
    def train(self, file_path, test_size=0.2, random_state=42):
        """
        训练模型
        """
        # 1. 加载数据
        print("=== 开始加载数据 ===")
        df = self.load_and_prepare_data(file_path)
        
        # 2. 应用文本预处理
        df['processed_message'] = df['message'].apply(self.preprocess_text)
        
        # 3. 划分训练集和测试集
        X = df['processed_message']
        y = df['label_num']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n=== 数据划分结果 ===")
        print(f"训练集大小: {X_train.shape[0]}")
        print(f"测试集大小: {X_test.shape[0]}")
        
        # 4. 文本向量化（将文本转换为词频矩阵）
        print("\n=== 开始文本向量化 ===")
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        print(f"词汇表大小: {len(self.vectorizer.vocabulary_)}")
        
        # 5. 训练朴素贝叶斯模型
        print("\n=== 开始训练模型 ===")
        self.classifier.fit(X_train_vec, y_train)
        
        # 6. 在训练集和测试集上评估
        train_accuracy = self.classifier.score(X_train_vec, y_train)
        test_accuracy = self.classifier.score(X_test_vec, y_test)
        
        print(f"\n=== 模型训练完成 ===")
        print(f"训练集准确率: {train_accuracy:.4f}")
        print(f"测试集准确率: {test_accuracy:.4f}")
        
        return X_test_vec, y_test, X_test
    
    def evaluate(self, X_test_vec, y_test, X_test):
        """
        评估模型性能
        """
        # 预测
        y_pred = self.classifier.predict(X_test_vec)
        
        print("\n" + "="*50)
        print("模型详细评估报告")
        print("="*50)
        
        # 准确率
        accuracy = accuracy_score(y_test, y_pred)
        print(f"准确率 (Accuracy): {accuracy:.4f}")
        
        # 详细分类报告
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['正常邮件(ham)', '垃圾邮件(spam)']))
        
        # 混淆矩阵
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['ham', 'spam'],
                   yticklabels=['ham', 'spam'])
        plt.title('confusion matrix')
        plt.xlabel('predicted label')
        plt.ylabel('true label')
        plt.show()
        
        return accuracy

def main():
    """
    主函数
    """
    # 创建分类器实例
    spam_classifier = SpamClassifier()
    
    file_path = '/Users/liyang/VScodeProjects/mlnn/SMSSpamCollection.txt' 
    
    # 训练模型
    X_test_vec, y_test, X_test = spam_classifier.train(file_path)
    
    # 评估模型
    accuracy = spam_classifier.evaluate(X_test_vec, y_test, X_test)

if __name__ == "__main__":
    main()