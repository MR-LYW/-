import cv2
import numpy as np
import os
import warnings
import joblib
import time
from collections import Counter

warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

# ===================== 核心配置参数 =====================
# 训练相关配置
DATA_DIR = "zhuaqu"  # 训练数据目录（分类1/2/3/4）
IMG_SIZE = (64, 64)  # 训练时的特征提取尺寸
PREDICT_IMG_SIZE = (128, 128)  # 摄像头预测时的输入尺寸（匹配第二段代码）
CATEGORIES = ["1", "2", "3", "4"]  # 分类类别
RANDOM_SEED = 42
PCA_VARIANCE = 0.98
TOP_K_FEATURES = 2000

# 摄像头配置
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.5

# 数字检测参数（适配第二段代码）
MIN_CONTOUR_AREA = 10000  # 最小轮廓面积（匹配第二段代码）
RECT_KERNEL_SIZE = (11, 11)  # 闭操作核尺寸
# 显示配置
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1
FONT_THICKNESS = 2
COLOR = (0, 255, 0)  # 预测文字颜色
RECT_COLOR = (0, 0, 255)  # 检测框颜色


# ===================== 核心工具函数（第一段代码复用） =====================
def safe_image_read(img_path):
    """安全读取图片（兼容中文路径）"""
    try:
        with open(img_path, 'rb') as f:
            img_data = np.frombuffer(f.read(), np.uint8)
        img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"读取图片失败: {e}")
        return None


def native_oversampling(X, y):
    """原生过采样实现样本均衡"""
    class_counts = Counter(y)
    max_count = max(class_counts.values())
    target_count = int(max_count * 0.95)

    class_data = {label: X[y == label] for label in class_counts}
    oversampled_X, oversampled_y = [], []

    for label in class_data:
        data = class_data[label]
        oversampled_X.extend(data)
        oversampled_y.extend([label] * len(data))

        if len(data) >= target_count:
            continue

        need_samples = target_count - len(data)
        np.random.seed(RANDOM_SEED)
        for _ in range(need_samples):
            idx = np.random.randint(0, len(data))
            base = data[idx].copy()
            noise = np.random.normal(0, 0.01, base.shape)
            new_sample = base + noise
            new_sample = (new_sample - new_sample.min()) / (new_sample.max() - new_sample.min() + 1e-8)
            new_sample = new_sample * (data.max() - data.min()) + data.min()

            oversampled_X.append(new_sample)
            oversampled_y.append(label)

    return np.array(oversampled_X), np.array(oversampled_y)


def extract_feature(img):
    """提取HOG+颜色特征（第一段代码核心）"""
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

    # HOG特征
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    hog = cv2.HOGDescriptor(_winSize=(64, 64), _blockSize=(16, 16), _blockStride=(8, 8),
                            _cellSize=(8, 8), _nbins=18, _gammaCorrection=True)
    hog_feat = hog.compute(gray).flatten()

    # 颜色直方图
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = []
    for c in range(3):
        h = cv2.calcHist([hsv], [c], None, [180 if c == 0 else 256], [0, 180 if c == 0 else 256])
        hist.append(cv2.normalize(h, h).flatten())
    color_feat = np.hstack(hist)

    # 特征融合归一化
    feat = np.hstack([hog_feat / (np.linalg.norm(hog_feat) + 1e-8),
                      color_feat / (np.linalg.norm(color_feat) + 1e-8)])
    return feat


def load_data():
    """加载并预处理训练数据（第一段代码）"""
    class_feats = {0: [], 1: [], 2: [], 3: []}
    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp'}

    for label, cat in enumerate(CATEGORIES):
        cat_dir = os.path.join(DATA_DIR, cat)
        if not os.path.exists(cat_dir):
            print(f"警告：分类目录 {cat_dir} 不存在")
            continue

        for fname in os.listdir(cat_dir):
            if os.path.splitext(fname)[1].lower() not in valid_ext:
                continue

            img_path = os.path.join(cat_dir, fname)
            img = safe_image_read(img_path)
            if img is None:
                continue

            img = cv2.resize(img, IMG_SIZE)
            feat = extract_feature(img)
            if not np.isnan(feat).any():
                class_feats[label].append(feat)

    # 数据增强
    max_samples = max([len(v) for v in class_feats.values()])
    features, labels = [], []
    for label in class_feats:
        feats = class_feats[label]
        if not feats:
            continue

        aug_feats = feats.copy()
        while len(aug_feats) < int(max_samples * 0.95):
            # 随机选择样本增强
            cat_dir = os.path.join(DATA_DIR, CATEGORIES[label])
            fname = np.random.choice(os.listdir(cat_dir))
            img_path = os.path.join(cat_dir, fname)
            img = safe_image_read(img_path)
            if img is None:
                continue

            img = cv2.resize(img, IMG_SIZE)
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)
            aug_feats.append(extract_feature(img))

        features.extend(aug_feats)
        labels.extend([label] * len(aug_feats))

    return np.array(features), np.array(labels)


def train_model(X, y):
    """训练融合模型（第一段代码）"""
    print("开始训练模型...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # 预处理管道
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_select', SelectKBest(f_classif, k=min(TOP_K_FEATURES, X_train.shape[1]))),
        ('pca', PCA(n_components=PCA_VARIANCE, random_state=RANDOM_SEED))
    ])

    X_train_proc = pipeline.fit_transform(X_train, y_train)
    X_train_bal, y_train_bal = native_oversampling(X_train_proc, y_train)
    X_test_proc = pipeline.transform(X_test)

    # 定义模型
    svm = GridSearchCV(SVC(class_weight='balanced', probability=True, random_state=RANDOM_SEED),
                       param_grid={'C': [1, 5, 10], 'gamma': ['scale', 'auto'], 'kernel': ['rbf', 'linear']},
                       cv=3, scoring='f1_macro', n_jobs=-1)

    rf = GridSearchCV(RandomForestClassifier(class_weight='balanced', random_state=RANDOM_SEED),
                      param_grid={'n_estimators': [100, 200], 'max_depth': [10, None]},
                      cv=3, scoring='f1_macro', n_jobs=-1)

    knn = GridSearchCV(KNeighborsClassifier(),
                       param_grid={'n_neighbors': [3, 5], 'weights': ['uniform', 'distance']},
                       cv=3, scoring='f1_macro', n_jobs=-1)

    # 模型融合
    ensemble = VotingClassifier(estimators=[('svm', svm), ('rf', rf), ('knn', knn)],
                                voting='soft', weights=[2, 1, 1], n_jobs=-1)
    ensemble.fit(X_train_bal, y_train_bal)

    # 评估
    test_pred = ensemble.predict(X_test_proc)
    print(f"\n测试集准确率：{accuracy_score(y_test, test_pred):.4f}")
    print("分类报告：\n", classification_report(y_test, test_pred, target_names=CATEGORIES))

    # 保存模型（供摄像头预测使用）
    joblib.dump(ensemble, 'trained_ensemble_model.joblib')
    joblib.dump(pipeline, 'trained_pipeline.joblib')
    print("\n模型已保存为：trained_ensemble_model.joblib 和 trained_pipeline.joblib")

    return ensemble, pipeline


# ===================== 摄像头检测函数（第二段代码整合） =====================
def auto_canny(image, sigma=0.33):
    """替代imutils.auto_canny，移除第三方依赖"""
    v = np.median(image)
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    edged = cv2.Canny(image, lower, upper)
    return edged


def camera_detection(model, pipeline):
    """摄像头实时数字检测与分类（整合第二段代码）"""
    print("\n启动摄像头检测...")
    print("按 ESC 键退出")

    # 打开摄像头
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"错误：无法打开摄像头（索引={CAMERA_INDEX}）")
        return

    # 设置摄像头参数
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减少延迟

    rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, RECT_KERNEL_SIZE)

    while True:
        flag, frame = cap.read()
        if frame is None:
            continue

        if flag:
            frame_copy = frame.copy()
            frame_copy_2 = frame.copy()

            # 1. 预处理（第二段代码逻辑）
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 自动阈值二值化
            frame_ths = cv2.threshold(frame_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            # 闭操作
            img_closed = cv2.morphologyEx(frame_ths, cv2.MORPH_CLOSE, rectKernel)
            # Canny边缘检测（替代imutils）
            temp = auto_canny(img_closed)
            # 查找轮廓
            contours, hierarchy = cv2.findContours(temp, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

            # 2. 遍历轮廓检测数字
            for _, c in enumerate(contours):
                area = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)

                # 过滤面积（匹配第二段代码）
                if area > MIN_CONTOUR_AREA:
                    # 绘制检测框
                    cv2.rectangle(frame_copy, (x, y), (x + w, y + h), RECT_COLOR, 2)
                    # 裁剪数字区域
                    res_img = frame_copy_2[y:y + h, x:x + w]

                    try:
                        # 3. 预处理（匹配模型输入）
                        # 方式1：使用第一段的特征提取逻辑（推荐，与训练一致）
                        img = cv2.resize(res_img, IMG_SIZE)
                        feat = extract_feature(img).reshape(1, -1)
                        feat_proc = pipeline.transform(feat)

                        # 方式2：兼容第二段代码的128x128灰度逻辑（注释掉方式1可启用）
                        # img = cv2.resize(res_img, PREDICT_IMG_SIZE)
                        # img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        # feat = img.reshape(1, -1)
                        # feat_proc = pipeline.transform(feat)

                        # 4. 预测
                        pred_idx = model.predict(feat_proc)[0]
                        pred_class = CATEGORIES[pred_idx]
                        # 获取置信度
                        prob = model.predict_proba(feat_proc)[0][pred_idx]

                        # 5. 绘制预测结果
                        text = f"Pred: {pred_class} ({prob:.2f})"
                        cv2.putText(frame_copy, text, (int(x), int(y) - 10),
                                    FONT, FONT_SCALE, COLOR, FONT_THICKNESS)

                    except Exception as e:
                        # 预测异常时跳过
                        print(f"预测异常: {e}")
                        continue

            # 显示画面
            cv2.imshow("数字识别 - 按ESC退出", frame_copy)

            # 按ESC退出
            if cv2.waitKey(1) & 0xFF == 27:
                break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("摄像头检测已退出")


# ===================== 主程序入口 =====================
if __name__ == "__main__":
    # 步骤1：加载训练数据
    print("加载训练数据...")
    X, y = load_data()
    if len(X) == 0:
        print("错误：未加载到任何训练数据，请检查DATA_DIR目录")
        exit(1)
    print(f"成功加载 {len(X)} 个训练样本")

    # 步骤2：训练模型（首次运行训练，后续可注释训练步骤直接加载模型）
    model, pipeline = train_model(X, y)

    # 可选：跳过训练，直接加载已保存的模型
    # print("加载已训练的模型...")
    # model = joblib.load('trained_ensemble_model.joblib')
    # pipeline = joblib.load('trained_pipeline.joblib')

    # 步骤3：启动摄像头检测
    camera_detection(model, pipeline)