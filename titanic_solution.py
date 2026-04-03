#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Kaggle Titanic: Machine Learning from Disaster 完整解决方案
作者: 龚少俊杰
日期: 2026-04-03
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体，避免画图时中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """加载数据"""
    print("="*50)
    print("1. 数据加载")
    print("="*50)
    
    # 加载训练集和测试集
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    gender_submission = pd.read_csv('gender_submission.csv')
    
    print(f"训练集大小: {train_df.shape}")
    print(f"测试集大小: {test_df.shape}")
    print(f"提交示例大小: {gender_submission.shape}")
    
    return train_df, test_df, gender_submission

def explore_data(train_df, test_df):
    """数据探索"""
    print("\n" + "="*50)
    print("2. 数据探索")
    print("="*50)
    
    # 查看数据基本信息
    print("\n训练集基本信息:")
    print(train_df.info())
    
    # 查看缺失值
    print("\n训练集缺失值统计:")
    print(train_df.isnull().sum())
    
    print("\n测试集缺失值统计:")
    print(test_df.isnull().sum())
    
    # 查看目标变量分布
    print("\n目标变量分布:")
    survival_dist = train_df['Survived'].value_counts(normalize=True) * 100
    print(f"死亡: {survival_dist[0]:.2f}%")
    print(f"生存: {survival_dist[1]:.2f}%")
    
    return

def feature_engineering(train_df, test_df):
    """特征工程"""
    print("\n" + "="*50)
    print("3. 特征工程")
    print("="*50)
    
    # 合并训练集和测试集，方便统一处理
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 1. 从名字中提取头衔
    full_df['Title'] = full_df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # 将稀有头衔合并
    title_mapping = {
        'Mr': 'Mr',
        'Miss': 'Miss',
        'Mrs': 'Mrs',
        'Master': 'Master',
        'Dr': 'Officer',
        'Rev': 'Officer',
        'Col': 'Officer',
        'Major': 'Officer',
        'Mlle': 'Miss',
        'Ms': 'Miss',
        'Lady': 'Royalty',
        'Sir': 'Royalty',
        'Don': 'Royalty',
        'Jonkheer': 'Royalty',
        'Countess': 'Royalty',
        'Capt': 'Officer',
        'Mme': 'Mrs'
    }
    full_df['Title'] = full_df['Title'].map(title_mapping)
    
    # 2. 家庭大小
    full_df['FamilySize'] = full_df['SibSp'] + full_df['Parch'] + 1
    
    # 3. 是否独自一人
    full_df['IsAlone'] = 0
    full_df.loc[full_df['FamilySize'] == 1, 'IsAlone'] = 1
    
    # 4. 缺失值处理
    # Age: 使用Title和Pclass的中位数填充
    full_df['Age'] = full_df.groupby(['Title', 'Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
    
    # Embarked: 使用众数填充
    full_df['Embarked'] = full_df['Embarked'].fillna(full_df['Embarked'].mode()[0])
    
    # Fare: 使用Pclass的中位数填充
    full_df['Fare'] = full_df.groupby(['Pclass'])['Fare'].transform(lambda x: x.fillna(x.median()))
    
    # Cabin: 只取首字母
    full_df['Cabin'] = full_df['Cabin'].fillna('U')  # U表示Unknown
    full_df['Cabin'] = full_df['Cabin'].str[0]
    
    # 5. 年龄分组
    full_df['AgeGroup'] = pd.cut(full_df['Age'], bins=[0, 16, 32, 48, 64, 80], labels=['Child', 'Young', 'Adult', 'Middle', 'Old'])
    
    # 6. 票价分组
    full_df['FareGroup'] = pd.qcut(full_df['Fare'], 4, labels=['Low', 'Medium', 'High', 'VeryHigh'])
    
    # 7. 性别编码
    full_df['Sex'] = full_df['Sex'].map({'male': 0, 'female': 1})
    
    # 8. 其他分类特征编码
    le = LabelEncoder()
    for col in ['Embarked', 'Title', 'Cabin', 'AgeGroup', 'FareGroup']:
        full_df[col] = le.fit_transform(full_df[col].astype(str))
    
    # 分离回训练集和测试集
    train_df = full_df[full_df['Survived'].notnull()]
    test_df = full_df[full_df['Survived'].isnull()]
    
    print("特征工程完成！")
    print(f"处理后训练集大小: {train_df.shape}")
    print(f"处理后测试集大小: {test_df.shape}")
    
    return train_df, test_df

def select_features(train_df, test_df):
    """特征选择"""
    print("\n" + "="*50)
    print("4. 特征选择")
    print("="*50)
    
    # 选择特征
    features = [
        'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare',
        'Title', 'FamilySize', 'IsAlone', 'Embarked', 'Cabin',
        'AgeGroup', 'FareGroup'
    ]
    
    X = train_df[features]
    y = train_df['Survived']
    X_test = test_df[features]
    
    print(f"选择的特征: {features}")
    print(f"特征数量: {len(features)}")
    
    return X, y, X_test, test_df['PassengerId']

def train_model(X, y):
    """模型训练"""
    print("\n" + "="*50)
    print("5. 模型训练")
    print("="*50)
    
    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # 使用随机森林分类器
    print("训练随机森林模型...")
    
    # 网格搜索找最优参数
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        n_jobs=-1,
        scoring='accuracy',
        verbose=1
    )
    
    grid_search.fit(X_train_scaled, y_train)
    
    print(f"最优参数: {grid_search.best_params_}")
    print(f"交叉验证最佳得分: {grid_search.best_score_:.4f}")
    
    # 使用最优模型
    best_model = grid_search.best_estimator_
    
    # 在验证集上评估
    y_pred = best_model.predict(X_val_scaled)
    val_accuracy = accuracy_score(y_val, y_pred)
    
    print(f"\n验证集准确率: {val_accuracy:.4f}")
    print("\n分类报告:")
    print(classification_report(y_val, y_pred))
    
    # 混淆矩阵
    cm = confusion_matrix(y_val, y_pred)
    print("\n混淆矩阵:")
    print(cm)
    
    # 交叉验证
    cv_scores = cross_val_score(best_model, X, y, cv=10, scoring='accuracy')
    print(f"\n10折交叉验证平均准确率: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return best_model, scaler, cv_scores.mean()

def plot_feature_importance(model, X, features):
    """绘制特征重要性"""
    print("\n" + "="*50)
    print("6. 特征重要性分析")
    print("="*50)
    
    # 获取特征重要性
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # 打印特征重要性
    print("\n特征重要性排名:")
    for f in range(X.shape[1]):
        print(f"{f+1}. {features[indices[f]]}: {importances[indices[f]]:.4f}")
    
    # 绘制特征重要性图
    plt.figure(figsize=(12, 8))
    plt.title('特征重要性', fontsize=14)
    plt.bar(range(X.shape[1]), importances[indices], color='skyblue')
    plt.xticks(range(X.shape[1]), [features[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("\n特征重要性图已保存为: feature_importance.png")
    
    return

def generate_submission(model, scaler, X_test, passenger_ids):
    """生成提交文件"""
    print("\n" + "="*50)
    print("7. 生成提交文件")
    print("="*50)
    
    # 标准化测试集
    X_test_scaled = scaler.transform(X_test)
    
    # 预测
    predictions = model.predict(X_test_scaled)
    
    # 创建提交文件
    submission = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': predictions.astype(int)
    })
    
    # 保存文件
    submission.to_csv('submission.csv', index=False)
    print(f"提交文件已保存为: submission.csv")
    print(f"预测结果分布:")
    print(submission['Survived'].value_counts())
    
    return submission

def main():
    """主函数"""
    print("Kaggle Titanic: Machine Learning from Disaster 解决方案")
    print("="*60)
    
    # 1. 加载数据
    train_df, test_df, gender_submission = load_data()
    
    # 2. 数据探索
    explore_data(train_df, test_df)
    
    # 3. 特征工程
    train_processed, test_processed = feature_engineering(train_df, test_df)
    
    # 4. 特征选择
    X, y, X_test, passenger_ids = select_features(train_processed, test_processed)
    
    # 5. 模型训练
    model, scaler, cv_score = train_model(X, y)
    
    # 6. 特征重要性分析
    features = X.columns.tolist()
    plot_feature_importance(model, X, features)
    
    # 7. 生成提交文件
    submission = generate_submission(model, scaler, X_test, passenger_ids)
    print("训练完成")
    print(f"交叉验证平均准确率: {cv_score:.4f}")
    
    
    return

if __name__ == "__main__":
    main()
