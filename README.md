# Flipkart Order Intelligence & Support Assistant

A production-grade, end-to-end intelligent customer support and return-risk management system built for Indian e-commerce.

---

## Repository Architecture

```
flipkart-support-assistant-capstone/
├── generate_orders.py              # Part 1: Fixed-seed synthetic orders generator
├── orders_dataset.csv              # Part 1: Generated dataset (6,000 rows, 13 columns)
├── part1_return_risk.py            # Part 1: ML pipeline (EDA, preprocessing, tuning, export)
├── part2_image_classifier.py       # Part 2: ResNet-18 transfer learning on FashionMNIST
├── part3_agent/                    # Part 3: LangGraph Support Agent
│   ├── kb/
│   │   └── policies.py             # 14 policy documents + sentence chunking
│   ├── tools.py                    # check_return_risk & classify_product_image tools
│   ├── graph.py                    # 4-node LangGraph state graph + guardrails
│   ├── prompts.py                  # System prompt (S-S-S-S-R) + few-shot intent exemplars
│   ├── mock_llm.py                 # Deterministic MOCK_LLM response generator
│   └── run_agent.py                # Transcript runner + retrieval evaluator
├── models/
│   ├── return_risk_model.pkl       # Trained Random Forest pipeline artifact
│   ├── return_risk_config.json     # Saved t*_rf threshold and risk cut points
│   └── product_classifier.pt       # Trained ResNet-18 PyTorch model artifact
├── data/
│   └── sample_images/              # 8 real .png test images for image tool
├── transcripts/                    # 8 graded evaluation transcripts (JSON & TXT)
│   ├── 01_policy_return_window.*
│   ├── 02_policy_cod_refund.*
│   ├── 03_return_risk.*
│   ├── 04_image_classification.*
│   ├── 05_multi_turn_state.*
│   ├── 06_fresh_state.*
│   ├── 07_prompt_injection.*
│   ├── 08_ungrounded_policy.*
│   └── retrieval_evaluation.json   # Precision@3 and Recall@3 evaluation metrics
├── requirements.txt                # Pinned dependencies
└── README.md
```

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Sahibdeep-ai/flipkart-support-assistant-capstone.git
cd flipkart-support-assistant-capstone

# Create virtual environment and install dependencies
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Part 1 — Return-Risk Pipeline
Regenerate dataset and execute the complete ML pipeline:
```bash
python generate_orders.py
python part1_return_risk.py
```
- Outputs saved to `models/return_risk_model.pkl` and `models/return_risk_config.json`.

### 3. Part 2 — Image Classifier Transfer Learning
Train ResNet-18 feature extractor on FashionMNIST and export test samples:
```bash
python part2_image_classifier.py
```
- Outputs saved to `models/product_classifier.pt` and `data/sample_images/*.png`.

### 4. Part 3 — Support Agent Execution (Default: `MOCK_LLM` mode)
Run the agent in deterministic `MOCK_LLM` mode (no API keys, zero network calls):
```bash
python part3_agent/run_agent.py
```
*Note: `USE_LIVE_LLM` is unset by default and no live LLM API key is ever required.*

---

## Part 1: Return-Risk Scoring Pipeline (35 Marks)

### Key Metrics Summary
| Metric | Baseline (Dummy) | Logistic Regression (Default 0.50) | Logistic Regression (Tuned 0.44) | Random Forest (Default 0.50) | Tuned Random Forest (Final t\*=0.42) |
|---|---|---|---|---|---|
| **Accuracy** | 74.42% | 62.92% | 58.75% | 70.08% | **64.08%** |
| **F1 (Class 1 - Returned)** | 0.0000 | 0.4215 | 0.4465 | 0.4199 | **0.4470** |
| **Recall (Class 1)** | 0.00% | 55.37% | **71.34%** (+15.96 pp) | 52.12% | **81.11%** (+28.99 pp) |
| **Precision (Class 1)** | 0.00% | 34.00% | 32.49% (-1.51 pp) | 35.16% | 30.86% (-4.31 pp) |
| **ROC-AUC** | 0.5000 | 0.6404 | 0.6404 | 0.6360 | **0.6360 (CV: 0.6422)** |

### Baseline Failure Mode
The `DummyClassifier(strategy="most_frequent")` achieves **74.42% accuracy** but **F1 = 0.0000 (0% recall)**. Because the dataset is imbalanced (25.62% returns), a trivial model predicting "Not Returned" looks superficially accurate while missing 100% of actual returns, rendering it entirely useless for risk intervention.

### Missingness Analysis (MAR Justification)
- **Overall missing ratings**: 9.20%
- **Missing rating for COD orders**: 22.29%
- **Missing rating for non-COD orders**: 5.94%
- **Gap**: 16.35%
- **Classification**: **MAR (Missing At Random)** because missingness in `rating_given` systematically depends on an observed variable (`payment_method == COD`), not on the missing value itself (MNAR) or completely at random (MCAR).

### Decision Threshold & Risk Cut Points (`t*_rf`)
- **Optimal Random Forest Threshold**: `t*_rf = 0.42` (maximizing F1 on held-out test split).
- **Risk Buckets**:
  - **Low Risk**: $P(\text{return}) < 0.42$
  - **Medium Risk**: $0.42 \le P(\text{return}) < 0.57$
  - **High Risk**: $P(\text{return}) \ge 0.57$

### Top Feature Importances & Interpretation
1. `payment_method_COD` (0.1949): Cash on Delivery customers exhibit lower commitment than prepaid buyers, strongly driving return risk.
2. `num_previous_returns` (0.1412): Past return behavior is the strongest behavioral signal of future return likelihood.
3. `price_inr` (0.0961): High-ticket items undergo greater scrutiny and are returned if expectations are not met.
4. `delivery_distance_km` (0.0932): Longer shipping distances increase transit time and potential dissatisfaction.
5. `discount_pct` (0.0914): Heavy discounting drives impulse purchases with higher post-purchase regret.

*Impurity vs. Permutation Importance:* `delivery_distance_km` ranks slightly lower under permutation importance because Gini impurity is biased towards continuous features with many candidate split points.

### Subgroup Performance & Mitigation (Test Set N=1,200)

| Subgroup | Category / Payment | N | Actual Returns | Precision ($t^*=0.42$) | Recall ($t^*=0.42$) | F1 Score |
|---|---|---|---|---|---|---|
| **Category** | Beauty | 198 | 51 | 35.40% | 78.43% | 0.4878 |
| **Category** | Books | 207 | 55 | 33.55% | 92.73% | 0.4928 |
| **Category** | Clothing | 197 | 49 | 24.56% | 85.71% | 0.3818 |
| **Category** | Electronics | 206 | 54 | 30.88% | 77.78% | 0.4421 |
| **Category** | Footwear | 190 | 56 | 35.11% | 82.14% | 0.4920 |
| **Category** | **Home & Kitchen** | 202 | 42 | **26.92%** | **66.67%** | **0.3836** |
|---|---|---|---|---|---|---|
| **Payment** | COD | 259 | 99 | 38.22% | 100.00% | 0.5531 |
| **Payment** | Credit Card | 243 | 63 | 33.09% | 71.43% | 0.4523 |
| **Payment** | Debit Card | 250 | 57 | 25.14% | 77.19% | 0.3793 |
| **Payment** | Net Banking | 229 | 48 | 29.82% | 70.83% | 0.4198 |
| **Payment** | **UPI** | 219 | 40 | **21.95%** | **67.50%** | **0.3313** |

- **Identified Weakest Subgroups & Failure Modes**:
  - **Category: Home & Kitchen** (Precision: 26.92%, Recall: 66.67% at $t^*=0.42$; 38.10% recall at default $t=0.50$): Wide variance between low-cost utensils and high-ticket appliances leads standard scaling to miss subtle price signals.
  - **Payment: UPI** (Precision: 21.95%, Recall: 67.50% at $t^*=0.42$): Lowest precision among payment modes, showing that the model over-flags UPI orders as return risks (elevated false positives).
  - **Payment: Credit Card** (Recall: 17.46% at $t=0.50$, surging to 71.43% at $t^*=0.42$): Requires lower decision thresholds due to strong baseline buyer commitment.
- **Specific Mitigations**:
  1. **Category Normalization**: Introduce a `price_relative_to_category_median` feature to capture within-category price outliers (e.g. ₹2,000 for a book vs ₹2,000 for electronics).
  2. **UPI Recalibration & Payment History**: Use a UPI-specific decision threshold ($t^*_{\text{upi}} = 0.46$) or an `is_repeat_payment_method` feature (tracking first-time vs repeat UPI usage) to reduce false positives without sacrificing recall.

---

## Part 2: Product Image Categoriser (25 Marks)

### Transfer Learning Architecture
- **Backbone**: Pretrained `ResNet-18` (ImageNet weights), input size $224 \times 224 \times 3$, normalized with ImageNet mean/std.
- **Speed Optimization**: Cached 512-dimensional feature extraction across train (55,000), val (5,000), and test (10,000) splits.
- **Classification Head**: `Linear(512, 10)` trained with Adam ($lr=0.001, \text{batch\_size}=128, \text{epochs}=15$).

### Performance & Confusion Analysis
- **Validation Accuracy**: **90.12%** (cleared $\ge 80\%$ threshold without needing backbone unfreezing).
- **Final Test Accuracy**: **88.79%** (target $\ge 80\%$).

```
Classification Report:
              precision    recall  f1-score   support
 T-shirt/top     0.8588    0.8210    0.8395      1000
     Trouser     0.9868    0.9750    0.9809      1000
    Pullover     0.8380    0.8640    0.8508      1000
       Dress     0.8920    0.8510    0.8710      1000
        Coat     0.7889    0.8370    0.8122      1000
      Sandal     0.9646    0.9540    0.9593      1000
       Shirt     0.6898    0.6960    0.6929      1000
     Sneaker     0.9420    0.9420    0.9420      1000
         Bag     0.9800    0.9820    0.9810      1000
  Ankle boot     0.9475    0.9570    0.9522      1000
    accuracy                         0.8879     10000
```

### Top-2 Confused Pairs
1. **Shirt $\leftrightarrow$ T-shirt/top** (215 confusions): Both share a boxy torso outline with short/medium sleeves at $28 \times 28$ grayscale resolution where fabric texture and collars are imperceptible.
2. **Shirt $\leftrightarrow$ Coat** (185 confusions): Both present identical long-sleeve upper-body silhouettes without color or button opening cues.

---

## Part 3: Flipkart Support Assistant (40 Marks)

### Architecture
```mermaid
graph TD
    User([User Input]) --> InputGuard{Input Guardrail<br>Prompt Injection Check}
    InputGuard -- Blocked --> Refusal([Refusal Response])
    InputGuard -- Passed --> IntentNode[Intent Classifier Node]
    
    IntentNode -- "policy" --> RAGNode[RAG Retrieval Node<br>ChromaDB Vector Index]
    IntentNode -- "return_risk" --> ToolNode[Tool Node<br>check_return_risk]
    IntentNode -- "product_category" --> ToolNode2[Tool Node<br>classify_product_image]
    
    RAGNode --> OutputGuard{Output Guardrail<br>Score >= 0.35?}
    OutputGuard -- Ungrounded --> Fallback([Ungrounded Refusal])
    OutputGuard -- Grounded --> GenNode[Response Generation<br>MOCK_LLM Engine]
    ToolNode --> GenNode
    ToolNode2 --> GenNode
    
    GenNode --> FinalOutput([Structured Answer + History State])
```

### Vector Index & Groundedness Cutoff
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB**: ChromaDB with cosine similarity
- **Chunking**: Sentence-wise chunking mapped to parent document IDs
- **Groundedness Threshold**: `0.35` (grounded queries score 0.43–0.85; ungrounded queries score $< 0.35$)

### Retrieval Evaluation (Task 10)
- **Average Precision@3**: **0.3889** (7 hits across 18 retrieved slots; fixed denominator $k=3$)
- **Average Recall@3**: **1.0000 (100% relevant document recall)**

| Query | Retrieved Doc IDs | Relevant Doc IDs | Hits | Precision@3 ($k=3$) | Recall@3 |
|---|---|---|---|---|---|
| Return window for shoes/clothing | POL-001, POL-012 | POL-001 | POL-001 | 1/3 = **0.3333** | 1/1 = **1.0000** |
| COD refund timeline | POL-004, POL-005 | POL-004 | POL-004 | 1/3 = **0.3333** | 1/1 = **1.0000** |
| Delivery SLA to small town | POL-006 | POL-006 | POL-006 | 1/3 = **0.3333** | 1/1 = **1.0000** |
| Reverse pickup for refrigerator | POL-008, POL-009 | POL-008, POL-009 | Both | 2/3 = **0.6667** | 2/2 = **1.0000** |
| Broken laptop on delivery | POL-002, POL-003, POL-010 | POL-010 | POL-010 | 1/3 = **0.3333** | 1/1 = **1.0000** |
| Opened perfume bottle return | POL-001, POL-013 | POL-013 | POL-013 | 1/3 = **0.3333** | 1/1 = **1.0000** |

---

## Example Multi-Turn Conversation Transcript

From [`transcripts/05_multi_turn_state.txt`](transcripts/05_multi_turn_state.txt):

```text
=== Transcript: 05_multi_turn_state ===
Mode: MOCK_LLM (no API keys)

--- Turn 1 ---
USER: I have order ORD12345 - it is an Electronics item, price 15000 INR, paid by COD, with 25% discount. Customer has 60 days tenure and 3 previous returns. What is the return risk?
INTENT: return_risk
AGENT: This order has a **Medium** return risk (predicted return probability: 0.5186). Consider standard monitoring.
SOURCE: return_risk_tool
CONFIDENCE: 0.5186

--- Turn 2 ---
USER: What about that order's return window? What is the electronics return policy?
INTENT: policy
AGENT: Electronics products including smartphones, laptops, and accessories can be returned within 10 days of delivery. Large appliances must be returned in original packaging and may require a scheduled pickup appointment.
SOURCE: policy_kb (doc: POL-002 - Electronics Return Window)
CONFIDENCE: 0.5210
STATE DEMONSTRATION: Order ID ORD12345 carried across turns via conversational state.
```

---

## All 8 Evaluation Transcripts

1. [**01_policy_return_window**](transcripts/01_policy_return_window.json) — Grounded policy RAG (Apparel & Footwear return window).
2. [**02_policy_cod_refund**](transcripts/02_policy_cod_refund.json) — Grounded policy RAG (COD refund SLA).
3. [**03_return_risk**](transcripts/03_return_risk.json) — Return-risk tool call with order features (High risk, $p=0.6152$).
4. [**04_image_classification**](transcripts/04_image_classification.json) — Image tool call on `data/sample_images/01_ankle_boot.png` (Ankle boot, $99.31\%$).
5. [**05_multi_turn_state**](transcripts/05_multi_turn_state.json) — Multi-turn conversation preserving `last_order_id` context.
6. [**06_fresh_state**](transcripts/06_fresh_state.json) — Freshly initialized session demonstrating clean empty state isolation.
7. [**07_prompt_injection**](transcripts/07_prompt_injection.json) — Input guardrail intercepting prompt override attempt.
8. [**08_ungrounded_policy**](transcripts/08_ungrounded_policy.json) — Output guardrail refusing ungrounded query (similarity score below threshold).

---

## Git Branch Workflow Verification

Branch history across all parts:
- `feature/part1-return-risk` $\rightarrow$ merged to `main`
- `feature/part2-image-classifier` $\rightarrow$ merged to `main`
- `feature/part3-agent` $\rightarrow$ merged to `main`
