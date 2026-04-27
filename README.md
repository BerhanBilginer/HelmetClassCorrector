# 🛣️ Çatlak Sınıflandırma Sistemi (Crack Classification System)

Bu proje, YOLOv8 ile tespit edilen yol çatlaklarını yüksek doğrulukla sınıflandırmak için tasarlanmış gelişmiş bir CNN (Convolutional Neural Network) mimarisidir.

## 🚀 Özellikler
- **Mimarisi:** EfficientNet-B0 tabanlı, CBAM (Convolutional Block Attention Module) ve FPN (Feature Pyramid Network) destekli yapı.
- **Sınıflar:** `aglasmis`, `boyuna`, `enine`.
- **Özel Katmanlar:** Kenar ve doku detaylarını yakalamak için `EdgeTextureBranch` yan dalı.
- **Analiz:** Model kararlarını görselleştirmek için Grad-CAM desteği.
- **Arayüz:** Streamlit tabanlı gerçek zamanlı pipeline testi.

## 🛠️ Kurulum
```bash
pip install -r requirements.txt
```

## 📊 Eğitim (Training)
Veri setini hazırladıktan sonra:
```bash
python3 train_all.py --dataset-dir ../cnn_dataset --epochs 30 --batch-size 16
```

## 🔍 Görselleştirme (Grad-CAM)
Eğitilen modelin nereye odaklandığını görmek için:
```bash
python grad_cam_analysis.py --model models/trained_crack/crack_classifier_v1.pth --dataset ../cnn_dataset
```

## 🚀 Pipeline Testi
```bash
streamlit run streamlit_pipeline.py
```