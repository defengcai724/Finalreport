# 期末報告:Fashion MNIST 服飾圖像辨識系統
使用 **TensorFlow / Keras** 建立卷積神經網路（CNN）模型，對 **Fashion MNIST** 10 類服飾資料集進行圖像分類訓練，並透過 **Gradio** 部署互動式網頁辨識介面。

## 專案特色
- **CNN 深度學習架構**：結合 `Conv2D`、`BatchNormalization`、`MaxPooling2D` 與 `Dropout` 提取服飾輪廓特徵並抑制過擬合。
- **資料增強 (Data Augmentation)**：於模型輸入層加入隨機水平翻轉、輕微旋轉與平移，提升泛化能力。
- **訓練優化機制**：導入 `EarlyStopping` 與 `ReduceLROnPlateau` 動態調整學習率並加速收斂（`batch_size=256`, `epochs=12`）。
- **視覺化評估**：產出訓練曲線（Accuracy / Loss）、混淆矩陣（Confusion Matrix）與分類報告。
- **Gradio 互動式介面**：支援上傳圖片即時辨識，並內建「自動反白顏色」選項以適配白底商品圖。

## 開發環境
- **平台**：Google Colab (NVIDIA T4 GPU)
- **框架與套件**：TensorFlow / Keras, NumPy, Matplotlib, Seaborn, Scikit-learn, Gradio, Pillow

## 模型架構比較（進階 CNN vs 基礎 MLP）
| 項目 | 基礎入門版 (MLP) | 本專案版本 (CNN) |
| :--- | :--- | :--- |
| **網路架構** | `Flatten` + `Dense` | `Data Augmentation` + 2 組雙層 `Conv2D` 區塊 + `BN` + `Dropout` |
| **資料前處理** | 除以 255.0 | 除以 255.0 + 灰階通道擴充 + 即時資料增強 |
| **評估方式** | 僅輸出 Loss / Accuracy | 訓練曲線 + 混淆矩陣 + Classification Report |
| **應用介面** | 無 | Gradio Web UI 上傳辨識 |

## 模型分層架構 (Model Architecture)
```python
# 資料增強層：隨機水平翻轉、輕微旋轉與平移
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomTranslation(0.05, 0.05),
], name="data_augmentation")

# 建立 CNN 架構
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    data_augmentation,

    # 卷積區塊 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # 卷積區塊 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # 攤平與分類層
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```
採用序列式（`Sequential`）卷積神經網路（CNN），共分為輸入與資料增強、兩組雙層卷積特徵提取區塊，以及全連接分類層：

<img width="501" height="682" alt="image" src="https://github.com/user-attachments/assets/2c4fbe12-eb57-40eb-92e8-80c7d7dcfc88" />

| 階段 | 層級 (Layer) | 關鍵設定 / 輸出形狀 | 功用說明 |
| :--- | :--- | :--- | :--- |
| **輸入層** | `Input` | `(28, 28, 1)` | 接收 `28×28` 灰階影像 |
| **資料增強** | `RandomFlip` / `RandomRotation` / `RandomTranslation` | 水平翻轉、旋轉 ±5%、平移 ±5% | 僅在訓練階段啟用，增加資料多樣性、避免過擬合 |
| **卷積區塊 1** | `Conv2D` × 2 → `BatchNormalization` → `MaxPooling2D` → `Dropout` | 32 filters (`3×3`, `relu`, `same`)、池化 `2×2`、Dropout `0.25` | 提取基礎邊緣與輪廓特徵，並將特徵圖尺寸縮小為 `14×14` |
| **卷積區塊 2** | `Conv2D` × 2 → `BatchNormalization` → `MaxPooling2D` → `Dropout` | 64 filters (`3×3`, `relu`, `same`)、池化 `2×2`、Dropout `0.25` | 提取更抽象的服飾形狀與局部紋理，尺寸縮小為 `7×7` |
| **展平層** | `Flatten` | `7×7×64` → `3,136` | 將二維特徵圖攤平為一維向量 |
| **分類層** | `Dense` → `BatchNormalization` → `Dropout` | `128` 神經元 (`relu`)、Dropout `0.4` | 整合特徵進行高維度非線性組合 |
| **輸出層** | `Dense` | `10` 神經元 (`softmax`) | 輸出 10 個服飾類別的預測機率分布 |


## 訓練結果與視覺化

### 1. 訓練曲線 (Accuracy & Loss)
```python
# 1. Accuracy 與 Loss 曲線
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

```

<img width="1189" height="390" alt="image" src="https://github.com/user-attachments/assets/927488c0-84e4-4ba9-a896-66ebc5203374" />

> **圖表說明**：用來觀察模型在訓練過程中是否「有在進步」。
> - **Accuracy（準確率）**：兩條線越往上越接近 1 代表辨識越準。
> - **Loss（損失值）**：兩條線越往下越接近 0 代表誤差越小。
> - **看點**：如果訓練線（Train）和驗證線（Val）走向貼近，代表模型收斂穩定、沒有嚴重過擬合（Overfitting）。


### 2. 混淆矩陣 (Confusion Matrix)
```python
# 2. 預測測試集並繪製混淆矩陣

y_pred_probs = model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title('Confusion Matrix (Fashion MNIST)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
```
<img width="928" height="790" alt="image" src="https://github.com/user-attachments/assets/27287403-2d7d-4778-a4e8-3f33fc119123" />

> **圖表說明**：用來檢查模型「最容易把哪兩種衣服搞混」。
> - **橫軸**是模型預測的類別，**縱軸**是真實的答案。
> - **對角線數字越高（顏色越深）**代表預測正確的數量越多。
> - **看點**：對角線以外的數字就是誤判，通常外觀相近的類別（例如 `Shirt` 襯衫、`T-shirt/top` T恤、`Pullover` 毛衣）最容易互相混淆。

### 3. 分類報告(Classification Report)
```python
# 3. 印出詳細分類報告
print("\n分類報告 (Classification Report):")
print(classification_report(y_test, y_pred, target_names=class_names))
```
<img width="557" height="400" alt="image" src="https://github.com/user-attachments/assets/9deaed95-0d2d-4215-a050-f82b0fcfffcf" />

> **圖表說明**：將 10 個類別的表現拆開來打分數，比只看總準確率更客觀。
> - **Precision（精確率）**：模型猜是 A 的裡面，有多少真的都是 A（看有沒有亂猜）。
> - **Recall（召回率）**：所有真實的 A 裡面，模型成功抓出多少（看有沒有漏掉）。
> - **F1-score**：Precision 和 Recall 的綜合分數，越接近 1 表現越好。

## Gradio 實測與誤差分析
在實際上傳外部圖片測試時，觀察到資料集特性（黑底白字、單一主體、特定視角）對辨識準確率的顯著影響：

| 測試類型 | 圖片特徵 | 預測結果 | 分析說明 |
| :--- | :--- | :--- | :--- |
| **雜亂背景實拍圖** | 木地板背景、雙鞋俯視斜擺、開啟反白 | `T-shirt/top` (56%) — **誤判** | 背景雜訊縮至 `28x28` 後與主體糊在一起；且深底白鞋經反白後變成白底黑鞋，與訓練集分布相反。 |
| **白底去背商品圖** | 純白背景、單隻側面橫擺、開啟反白 | `Sneaker` (90%) — **正確** | 反白後為乾淨的「黑底白鞋」，且角度與訓練集高度一致，成功精準辨識。 |

### 實測截圖對照

#### 1. 誤判案例（雜亂背景）
<img width="100%" alt="誤判案例" src="https://github.com/user-attachments/assets/21ec9ece-5a96-452c-a29a-94c01ccb73b2" />

#### 2. 成功案例（白底去背 90%）
<img width="100%" alt="成功案例" src="https://github.com/user-attachments/assets/02c8ec6c-6253-4e29-9120-c2027a7ac62d" />

## 使用方式
1. 在 Google Colab 開啟 `fashion_mnist_cnn.ipynb`。
2. 將執行階段切換為 **T4 GPU**（`執行階段` → `變更執行階段類型` → `T4 GPU`）。
3. 依序執行各儲存格（Cell）完成套件安裝、模型訓練、評估與啟動 Gradio。
4. 點擊輸出所傳的公開連結即可在網頁測試。
   - **一般白底商品照**：請勾選「自動反白顏色」。
   - **黑底白圖 / 測試集範例**：請取消勾選「自動反白顏色」。

## 結論

這次做完 Fashion MNIST 圖像辨識專案，最大的心得就是「模型本身夠強，但給它看的圖片格式更重要」。

透過 CNN 卷積神經網路加上資料增強，模型在乾淨的測試集上能跑出很好的準確率；但實際丟外部照片進 Gradio 測試時，背景太雜亂或反白顏色搞反，它還是會直接看錯（例如把木地板上的白鞋當成衣服）。反過來，只要把圖片整理成跟訓練資料一樣的格式（純白背景去背、單隻側面擺放、開啟反白），辨識率馬上就衝到 90% 正確。

做 AI 影像辨識不只是把神經網路堆起來而已，「資料前處理」跟「讓輸入圖片符合模型學過的樣子」才是實際應用時準不準的關鍵。如果未來要將這次作品能直接拍手機照片就認出來，加上自動去背和置中裁切會是最直接的升級方向。
