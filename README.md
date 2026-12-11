# Customer Support Intelligence System

Analyses customer complaints (CFPB Consumer Complaint Database) using two approaches and compares them:

- **Traditional ML**: TF-IDF features with Logistic Regression, one model per task.
- **LLM + RAG**: a 4-bit quantized Phi-3 model served through Ollama, grounded on a local knowledge base with LlamaIndex and all-MiniLM-L6-v2 embeddings.

The tasks are product category, sentiment, urgency, department routing, and response category. Data preparation uses Apache Spark (PySpark).

Group 5, Big Data course (Prof. Dr. Tegawendé F. Bissyandé, Dr. Iyiola Emmanuel Olatunji).

## Project Overview

Modern financial institutions receive large volumes of unstructured customer feedback in the form of complaint narratives. Extracting useful information from these texts, identifying customer issues, prioritising urgent cases, and routing complaints to the appropriate departments can be time-consuming and resource-intensive.

This project explores how Big Data technologies and Large Language Models (LLMs) can be applied to this real-world problem using the CFPB Consumer Complaint Database.

The system processes customer complaint narratives and extracts actionable information through five tasks:
- Product category classification
- Sentiment analysis
- Urgency detection
- Department routing
- Response category classification

Two approaches are implemented and compared:

- **Traditional Machine Learning:** TF-IDF and Logistic Regression models provide a computationally efficient baseline for automated complaint classification.
- **LLM + RAG:** A quantized Phi-3 model combined with Retrieval-Augmented Generation (RAG) uses relevant information from a local knowledge base to classify complaints and generate contextual customer-support responses.

Apache Spark (PySpark) is used to prepare and process the complaint data. LlamaIndex and sentence-transformer embeddings support knowledge retrieval in the RAG pipeline.

The project evaluates whether LLM-based techniques offer advantages over traditional machine learning in understanding and responding to customer complaints. The comparison considers classification accuracy, macro F1-score, response quality, inference speed, and memory consumption.

From a business perspective, the system demonstrates the potential to reduce manual complaint-processing effort, improve complaint prioritisation and routing, and assist customer-support teams in drafting relevant responses. It also examines the trade-offs between prediction quality, response reliability, and computational cost.

## Technical Implementation

The project implements an end-to-end customer-support analysis system using Retrieval-Augmented Generation (RAG). The architecture combines Big Data preprocessing, traditional machine learning, semantic information retrieval, and a locally deployed Large Language Model.

The LLM-based pipeline consists of the following steps:

1. **Data preparation:** Apache Spark processes the CFPB Consumer Complaint Database and prepares complaint data for analysis.
2. **Knowledge-base preparation:** A local knowledge base provides reference information for customer-support analysis.
3. **Embedding generation:** The `all-MiniLM-L6-v2` sentence-transformer model converts knowledge-base documents into vector embeddings.
4. **Vector indexing and retrieval:** LlamaIndex builds a searchable vector index and retrieves the five most relevant text chunks for each complaint.
5. **LLM inference:** The retrieved context and complaint narrative are passed to the quantized Phi-3 model, running locally through Ollama.
6. **Structured analysis:** The LLM produces structured classifications for product category, sentiment, urgency, department routing, and response category.
7. **Response generation:** The model generates a customer-support response informed by the retrieved knowledge.
8. **User interface:** A Streamlit dashboard presents the results and allows users to compare the LLM + RAG approach with traditional machine-learning models.

The system uses structured JSON output and validates the generated classifications and responses to improve consistency and reduce unsuitable output.

This implementation demonstrates how a smaller locally deployed LLM can be integrated with semantic retrieval and Big Data preprocessing to address a practical customer-support problem.

## Advanced LLM Techniques

The project implements several advanced techniques to improve the efficiency and usefulness of a locally deployed Large Language Model.

### 1. 4-bit Quantization

The system uses Microsoft's Phi-3 Mini model, containing 3.8 billion parameters, served locally through Ollama.

The model uses the Q4_0 quantization format, which represents model weights using 4-bit quantization. This reduces the memory requirements compared with higher-precision model weights, making local LLM inference more accessible on hardware with limited resources.

The deployed model configuration was verified using `ollama show phi3`, which confirmed the following specifications:

| Property | Value |
|---|---|
| Architecture | Phi-3 |
| Parameters | 3.8B |
| Context length | 131,072 tokens |
| Quantization | Q4_0 |

### 2. Retrieval-Augmented Generation (RAG)

Instead of relying exclusively on the LLM's pretrained knowledge, the system uses Retrieval-Augmented Generation to provide relevant external information during inference.

LlamaIndex builds a vector index from the local customer-support knowledge base. The `all-MiniLM-L6-v2` embedding model converts documents into vector representations, allowing the system to retrieve the five most relevant text chunks for each complaint.

The retrieved information is included in the prompt passed to Phi-3, providing additional context for classification and response generation.

### 3. Structured Prompting and Output Validation

The LLM receives structured instructions defining the expected classification categories and response format.

A predefined JSON schema is used to guide structured output generation. The returned classifications are validated against the permitted categories, and generated responses undergo additional checks to reduce unsuitable output.

### 4. Model Evaluation

The project evaluates the advanced LLM pipeline against traditional machine-learning models using the same complaint evaluation dataset.

The evaluation considers:
- Classification accuracy and macro F1-score.
- Response relevance and factual consistency.
- Inference speed and throughput.
- Model loading and index-building time.
- Peak memory consumption.

This comparison highlights the trade-offs between model efficiency, classification performance, response quality, and computational requirements.

## Project structure

```
big-data-ticket-analysis/
├── app.py                      # Streamlit dashboard (Traditional ML vs LLM + RAG)
├── requirements.in             # Direct dependencies
├── requirements.txt            # Fully pinned dependencies (pip-compile, Python 3.13)
├── data/
│   ├── knowledge_base/         # Text files used by the RAG retriever
│   └── train_test/             # Training / evaluation datasets
├── results/                    # Trained models, metrics, predictions (generated)
└── src/
    ├── preprocessing/                  # Spark data preprocessing pipeline
│   ├── download_raw_data.py         # Downloads the CFPB Consumer Complaint Database.
│   ├── prepare_data.py              # Cleans and prepares the raw complaint data using PySpark.
│   ├── extract_narratives.py         # Extracts and processes complaint narratives for further analysis.
│   ├── analyze_complaints.py        # Generates summary statistics and analyses of the complaint dataset.
│   └── validate_data.py              # Validates the processed data and checks data quality.
└── models/                          # Model training, classification and evaluation
    ├── train_traditional_ml.py      # Trains and saves the five Traditional ML classification models.
    ├── customer_support_rag.py      # Implements the Phi-3 + RAG pipeline, including knowledge retrieval, classification and response generation.
    └── evaluate_models.py           # Evaluates and compares Traditional ML and LLM + RAG in terms of classification performance, response quality and computational performance.
```

## Data

The project uses three kinds of data.

**1. Raw CFPB complaints (`data/raw/`, not in the repository).** The Consumer Complaint Database export downloaded by `download_raw_data.py`. This is the full dataset and is only needed to reproduce the Spark pipeline.

**2. Processed complaints (`data/processed/`, not in the repository).** The output of the Spark steps (`prepare_data.py`, `extract_narratives.py`, `validate_data.py`). Spark cleans and transforms the full export so it can be used for the models and profiled for the scalability analysis. From this processed data, the group created:

- **Product category:** a 100,000-complaint training sample. `train_traditional_ml.py` splits it 80,000 for training and 20,000 for testing.
- **Other four tasks (sentiment, urgency, routing, response category):** 300 labelled complaints for training and 200 different complaints for testing. The 200 test complaints are the evaluation set used in the results.

**3. Shipped premade datasets (`data/train_test/`, in the repository).** The training and evaluation files the models actually use: the 100,000-complaint product sample, the four 300-record training label files, the 200-complaint `evaluation_dataset.csv`, and the premade response templates. The training and evaluation scripts read only from this folder. The 200 test complaints do not appear in any training file.

## Model execution during evaluation

The comparison script does not retrain the models.

- **Traditional ML:** loads the five previously trained `.joblib` models from `results/` and uses them to classify the evaluation complaints.
- **LLM + RAG:** connects to the existing Phi-3 model through Ollama, loads the embedding model, and rebuilds the vector index from `data/knowledge_base/` at the start of each evaluation run.

The index-building time is reported separately from RAG inference time. Traditional ML model-loading time is also reported separately from inference time.

## Storage requirements

| Item | Size |
|---|---|
| Repository (code, knowledge base, `requirements.*`) | about 0.3 MB |
| Premade datasets (`data/train_test/`) | about 45 MB |
| Trained models (`results/*.joblib`) | about 3 MB |
| Evaluation outputs (`results/*.csv`) | about 3 MB |
| Raw CFPB download (`data/raw/`) | 7.70 GB |
| Processed Spark output (`data/processed/`) | 2.41 GB |
| Ollama Phi-3 model (4-bit) | 2.2 GB |
| Python environment (`.venv`) | 2.70 GB |

The minimum disk space required to run the models and dashboard, without downloading the raw CFPB data or generating the full Spark output, is approximately 5.3 GB. Additional free space is recommended for temporary files and generated results.

## Dependencies

`requirements.in` lists the direct dependencies. `requirements.txt` is generated from it with `pip-compile`, which pins every package and its dependencies. To change a dependency, edit `requirements.in` and regenerate:

```bash
pip-compile --output-file=requirements.txt requirements.in
```

Do not edit `requirements.txt` by hand.

## Spark pipeline

The Spark steps process the full CFPB export. They produce the processed data described above. The models and dashboard do not read this output directly. It is used to create the training and test data and to demonstrate the scalability analysis.

## Scalability and Performance

The project uses Apache Spark (PySpark) to process the CFPB Consumer Complaint Database, demonstrating the ability to handle millions of unstructured customer complaint records.

### Big Data preprocessing results

The preprocessing pipeline was executed on the full dataset, consisting of 18 ZIP archives.

| Measurement | Result |
|---|---:|
| ZIP archives processed | 18 |
| Columns loaded | 16 |
| Records before cleaning | 14,482,997 |
| Records after cleaning | 12,738,328 |
| Duplicate records removed | 1,744,669 |
| Total processing time | 373.45 seconds |
| Output format | Parquet |

The pipeline completed in approximately 6.22 minutes. It uses PySpark to load the complaint data, normalize text fields, remove duplicate records, and save the consolidated dataset in Parquet format.

### Spark configuration

The experiment used the following Spark configuration:

- Execution mode: Local (`local[2]`)
- Driver memory: 8 GB
- Shuffle partitions: 400
- Adaptive Query Execution: Enabled

### Performance evaluation

The project also compares Traditional Machine Learning and LLM + RAG using inference speed, model loading time, index-building time, and memory consumption.

Traditional ML processes approximately 83 complaints per second, compared with approximately 0.48 complaints per second for LLM + RAG on the evaluation machine.

### Scalability limitations

The Spark experiment demonstrates processing more than 14 million complaint records on a local machine. It does not demonstrate a distributed multi-machine cluster or terabyte-scale processing.

The RAG implementation currently uses a local in-memory vector index rather than a dedicated distributed vector database.

### Model scalability

After preprocessing, the project creates training and evaluation datasets for the classification models:

- **Product classification:** 100,000 complaints, split into 80,000 training and 20,000 testing records.
- **Other classification tasks:** 300 labelled training records and a separate evaluation dataset of 200 complaints.

The Traditional ML models use TF-IDF and Logistic Regression, providing relatively fast inference. The LLM + RAG pipeline uses semantic embeddings and vector retrieval to provide relevant context to Phi-3.

The current RAG implementation uses LlamaIndex to build an in-memory vector index from a local knowledge base. It demonstrates semantic retrieval but does not yet use a dedicated distributed vector database.

### Performance evaluation

The two approaches are compared using:
- Classification accuracy and macro F1-score.
- Inference time and throughput.
- Model loading and index-building time.
- Peak memory consumption.

In the evaluation, Traditional ML processes approximately 83 complaints per second, compared with approximately 0.48 complaints per second for LLM + RAG on the test machine.

These measurements highlight the computational trade-off between lightweight machine-learning models and LLM-based analysis.

### Scalability limitations

Although Apache Spark is used to process the full CFPB dataset, the project does not demonstrate processing at terabyte scale or operating a distributed LLM inference system across multiple machines. The RAG index is currently built locally in memory.

The implementation therefore demonstrates Big Data preprocessing and performance evaluation on a multi-gigabyte dataset, while larger-scale distributed retrieval and LLM deployment remain potential extensions.


## Requirements

**System**
- Python 3.13 (the pinned `requirements.txt` was generated with 3.13)
- Java 17 or newer (required by PySpark 4.x)
- [Ollama](https://ollama.com) installed and running
- About 10 GB free RAM for the LLM run (peak memory measured at about 9.4 GB) and 8 GB for the Spark driver
- Roughly 50 GB of disk space if the full CFPB export is downloaded

**Windows only:** Spark writes files through Hadoop's file layer, which needs `winutils.exe` on Windows. Without it, the preprocessing steps that write output fail.
1. Download `winutils.exe` and `hadoop.dll` matching Hadoop 3.3.x from a trusted build (for example the `cdarlint/winutils` repository on GitHub).
2. Place them in `C:\hadoop\bin`.
3. Set the environment variable `HADOOP_HOME=C:\hadoop`, and add `%HADOOP_HOME%\bin` to `PATH`.
4. Open a new terminal before running the scripts.

Linux and macOS users do not need this step.

**Python packages**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**LLM model**

```bash
ollama pull phi3
```

The RAG code calls the `phi3` model tag. Ollama's default `phi3` build is 4-bit quantized (Q4_0), which matches the quantization reported in the evaluation.

## Running the project

Run all commands from the project root, because paths are relative to it.

1. **Download the raw CFPB data** (skip if you already have it)
   ```bash
   python src/preprocessing/download_raw_data.py
   ```
2. **Spark preparation**
   ```bash
   python src/preprocessing/prepare_data.py
   python src/preprocessing/extract_narratives.py
   python src/preprocessing/validate_data.py
   python src/preprocessing/analyze_complaints.py     # optional: summary statistics
   ```
3. **Train the traditional ML models**
   ```bash
   python src/models/train_traditional_ml.py
   ```
4. **Evaluate both approaches** (requires Ollama running with `phi3`)
   ```bash
   python src/models/evaluate_models.py
   ```
5. **Launch the dashboard**
   ```bash
   streamlit run app.py
   ```

Results are written to `results/`:
- `evaluation_metrics.csv`: accuracy, precision, recall and F1 per task and model
- `evaluation_performance.csv`: loading time, inference time, throughput and peak memory
- `evaluation_predictions.csv` and `response_comparison.csv`: per-complaint predictions and the response comparison

## Evaluation summary

Evaluated on 200 test complaints.

| Task | Model | Accuracy | Macro F1 |
|---|---|---|---|
| Product category | Traditional ML | 0.600 | 0.498 |
| Product category | LLM + RAG | 0.220 | 0.133 |
| Sentiment | Traditional ML | 0.855 | 0.493 |
| Sentiment | LLM + RAG | 0.970 | 0.328 |
| Urgency | Traditional ML | 0.585 | 0.469 |
| Urgency | LLM + RAG | 0.475 | 0.291 |
| Routing department | Traditional ML | 0.590 | 0.454 |
| Routing department | LLM + RAG | 0.355 | 0.248 |
| Response category | Traditional ML | 0.345 | 0.194 |
| Response category | LLM + RAG | 0.105 | 0.032 |

Speed: Traditional ML handles about 83 complaints per second. The LLM + RAG pipeline handles about 0.48 complaints per second on the test machine, roughly 170 times slower.

The LLM's high sentiment accuracy (0.97) alongside a macro F1 of 0.33 indicates that it mostly predicts the majority class and does not separate the minority classes. This accuracy figure should not be read as good performance.

### Response quality (manual review)

Ten complaints were selected at regular intervals (every 20th complaint) from the 200-complaint evaluation dataset. Each model's reply was rated out of 10 on three criteria: relevance to the complaint, factual consistency (no invented or incorrect claims), and overall evaluation of the reply as a response to the customer. Ratings were assigned by the group and are subjective, so treat them as a qualitative check rather than a measured metric. The full ratings are in `results/response_comparison.csv`. The response-generation approaches are structurally different. Traditional ML predicts a response category and selects an associated premade template, whereas LLM + RAG generates a complaint-specific response using Phi-3 and retrieved knowledge. Their response-quality scores should therefore be interpreted as a comparison of two different approaches rather than equivalent generation models.

| Criterion | Traditional ML (template) | LLM + RAG |
|---|---|---|
| Relevance | 3.9 | 4.6 |
| Factual consistency | 6.4 | 4.4 |
| Evaluation | 3.9 | 3.8 |
| Average | 4.75 | 4.27 |

The two approaches fail in different ways. The traditional ML replies are mostly generic templates. They are rarely wrong, but they often answer a different problem from the one the customer raised, such as replying about a refund to a fraud complaint. The LLM replies engage more with the specific issue, but some are written from the wrong point of view, some contain garbled text copied from the complaint, and a few invent facts about the situation. The LLM's relevance advantage is real but small, and its factual consistency is lower.

Because the sample is only ten complaints, these averages should not be presented as a result on their own. They support the qualitative finding that the LLM understands the content better and is less reliable in what it says.

## Known issues

- **Small training sets for some tasks.** Sentiment, urgency, routing and response models were trained on 300 labelled records each.
- **No automated tests.**

## Authors

Zhang Leo, Thomas Schneider
