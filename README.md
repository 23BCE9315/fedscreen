# FedScreen — Privacy-Preserving Federated Blood-Cell Screening

FedScreen is a multi-task deep learning system designed to screen blood-smear images for **malaria, anemia, and leukemia**.

It combines an EfficientNet-B0 backbone, CBAM attention heads, federated learning using FedProx, and Grad-CAM++ explainability.

The project uses a simulated multi-hospital training environment and provides an interactive **Streamlit application** for blood-smear image screening.

---

## Features

- **Multi-Disease Screening** – Predicts malaria, anemia, and leukemia using one shared deep learning model.
- **EfficientNet-B0 Backbone** – Extracts shared features from blood-cell images.
- **CBAM Attention** – Uses separate disease-specific attention heads.
- **Federated Learning** – Simulates five virtual hospitals using FedProx aggregation.
- **Multi-Task Learning** – Uses uncertainty-based loss weighting to balance the three classification tasks.
- **Explainable AI** – Generates Grad-CAM++ heatmaps to visualize image regions influencing predictions.
- **Interactive Dashboard** – Upload blood-smear images and view predictions through Streamlit.
- **Model Checkpoint Loading** – Loads the trained global model without downloading pretrained ImageNet weights at startup.

---

## System Architecture

FedScreen has two main workflows: federated model training and application-based inference.

### 1. Federated Training Architecture

```mermaid
flowchart TD
    A["Blood-Smear Datasets<br/>Malaria · Anemia · Leukemia"]
    B["Dataset Preparation<br/>Cleaning · Patient-Level Splitting<br/>70% Train · 15% Validation · 15% Test"]
    C["Five Virtual Hospital Clients<br/>Non-IID Data Distribution"]
    D["Local Model Training<br/>EfficientNet-B0 + GroupNorm<br/>Three CBAM Disease Heads"]
    E["FedProx Aggregation<br/>μ = 0.01 · Weighted Model Averaging"]
    F["Global Multi-Task Model<br/>Malaria · Anemia · Leukemia"]
    G["Trained Model Checkpoint"]

    A --> B
    B --> C
    C --> D
    D -->|"Local Model Updates"| E
    E -->|"Updated Global Weights"| C
    E --> F
    F --> G

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef training fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef federated fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#f3e8ff,stroke:#9333ea,color:#581c87

    class A,B data
    class C,D training
    class E federated
    class F,G output
```

### 2. Model Architecture

The model uses a shared feature extractor followed by three independent disease-specific classification heads.

```mermaid
flowchart TD
    A["Input Blood-Smear Image"]
    B["EfficientNet-B0 Backbone"]
    C["Group Normalization"]
    D["Shared Feature Representation"]

    E["Malaria CBAM Head"]
    F["Anemia CBAM Head"]
    G["Leukemia CBAM Head"]

    H["Malaria Prediction"]
    I["Anemia Prediction"]
    J["Leukemia Prediction"]

    A --> B --> C --> D
    D --> E --> H
    D --> F --> I
    D --> G --> J

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef backbone fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef heads fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#f3e8ff,stroke:#9333ea,color:#581c87

    class A input
    class B,C,D backbone
    class E,F,G heads
    class H,I,J output
```

### 3. Streamlit Inference Architecture

The deployed application loads the trained global checkpoint and performs predictions on uploaded images.

```mermaid
flowchart TD
    A["User Uploads Blood-Smear Image"]
    B["Streamlit Application<br/>fedscreen_app.py"]
    C["Image Preprocessing<br/>RGB Conversion · Resize to 128 × 128<br/>Pixel Scaling"]
    D["Trained Model<br/>fedscreen_model.py"]
    E["EfficientNet-B0 + CBAM Heads"]
    F["Three Disease Predictions"]
    G["Grad-CAM++ Explainability"]
    H["Results Dashboard<br/>Probabilities · Predictions · Heatmaps"]

    A --> B --> C --> D --> E --> F
    F --> G
    F --> H
    G --> H

    classDef input fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef processing fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef model fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#f3e8ff,stroke:#9333ea,color:#581c87

    class A,B input
    class C processing
    class D,E,F model
    class G,H output
```

---

## Model and Training Details

| Component | Implementation |
|---|---|
| Backbone | EfficientNet-B0 |
| Normalization | GroupNorm |
| Attention | CBAM |
| Classification | Three binary classification heads |
| Loss balancing | Kendall uncertainty weighting |
| Federated learning | FedProx |
| Virtual clients | 5 |
| FedProx coefficient | μ = 0.01 |
| Framework | PyTorch |
| Explainability | Grad-CAM++ |

### Datasets

The training pipeline uses blood-cell image datasets from the following sources:

- **Malaria:** NIH malaria cell image dataset.
- **Leukemia:** C-NMC 2019 dataset.
- **Anemia:** AneRBC-I dataset.

Patient/subject-level grouping is used when creating training, validation, and test splits to prevent samples from the same patient or subject from appearing across different splits.

### Federated Learning

The project simulates five virtual hospital clients with different disease distributions.

Each client performs local training, and model updates are combined using weighted aggregation with a FedProx proximal penalty to reduce client drift.

**Note:** This is a federated learning simulation using PyTorch. It does not implement live hospital connectivity, secure aggregation, or differential privacy.

---

## Deployment Architecture

The deployed application is separate from the model-training pipeline.

- `fedscreen_app.py` handles image uploads, preprocessing, predictions, and visualization.
- `fedscreen_model.py` defines the model architecture.
- `fedscreen_fedprox_global_model.pth` contains the trained global model weights.
- `requirements.txt` specifies the application dependencies.

The application loads the checkpoint using strict state-dictionary matching. It does not retrain the model or download ImageNet weights during startup.

---

## Project Structure

```text
FedScreen/
│
├── fedscreen_app.py
├── fedscreen_model.py
├── fedscreen_fedprox_global_model.pth
├── requirements.txt
└── README.md
```

---

## Run Locally

### Prerequisites

- Python
- pip
- Git

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd FedScreen
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```powershell
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run fedscreen_app.py
```

The application opens in your browser at the local URL provided by Streamlit.

**Important:** Keep `fedscreen_fedprox_global_model.pth` in the same directory as `fedscreen_app.py`.

---

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload the following four files:
   - `fedscreen_app.py`
   - `fedscreen_model.py`
   - `fedscreen_fedprox_global_model.pth`
   - `requirements.txt`
3. Open [Streamlit Community Cloud](https://share.streamlit.io/).
4. Connect your GitHub repository.
5. Set the main file path to `fedscreen_app.py`.
6. Select a compatible Python version in advanced settings if necessary.
7. Click **Deploy**.

The application loads the model checkpoint directly from the repository, so no Google Colab paths or external model downloads are required.

---

## Limitations

- The federated setup is simulated using virtual clients rather than deployed across actual hospitals.
- Secure aggregation and differential privacy are not implemented.
- The application uses a fixed 128 × 128 RGB image preprocessing pipeline.
- Model predictions depend on image quality and compatibility with the training data.
- Performance on images from unseen laboratories and imaging conditions requires further validation.
- The system is a research prototype, not a clinically validated diagnostic tool.

---

## Future Improvements

- Evaluate the model across additional hospitals and independent datasets.
- Implement secure aggregation and differential privacy.
- Improve model generalization across different imaging conditions.
- Explore lightweight model optimization for resource-constrained devices.
- Conduct additional experiments across multiple random seeds.

---

## Medical Disclaimer

FedScreen is an academic research prototype intended for experimental blood-cell screening.

Its predictions and confidence scores must not be used as a standalone medical diagnosis or as a substitute for professional medical evaluation. All results require appropriate clinical and laboratory verification.

---

## Author

**Durga Purini**

- GitHub: [23BCE9315](https://github.com/23BCE9315)
- LinkedIn: [Purini Durgamma](https://linkedin.com/in/purini-durgamma-a70510298)
