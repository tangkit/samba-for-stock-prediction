# SAMBA Stock Prediction Codebase – Comprehensive Walkthrough

This document is a long-form, plain-English tour of the entire repository. It is intentionally verbose (roughly 5000 words) so that a high-school student can understand every concept without having to look up jargon. It explains what the project does, how the files are organized, how data moves through the code, how the neural network is built, how training works, and why certain design choices were made. It also includes friendly tips and edge-case notes so you can adapt the code to your own experiments.

---

## 1) Why This Project Exists

Stock markets are noisy and complicated. Prices change because of many interacting factors: news, human behavior, macroeconomics, and hidden relationships between companies and sectors. Traditional models often struggle to capture both the **time-based patterns** (how things change day to day) and the **relationships between different signals** (how volume, momentum, and other indicators move together). This repository implements **SAMBA**, a research model that combines two modern ideas to tackle this:

1. **Mamba (selective state-space) sequence modeling**: a way to process sequences efficiently without the full cost of transformer self-attention. It uses learned continuous-time parameters that are discretized for each input sequence and then scanned across time to build outputs.
2. **Graph neural networks (GNNs)** with **Chebyshev polynomials**: a way to reason over a graph of features. Each feature becomes a node, and the connections between features are learned adaptively. Chebyshev polynomials let the model look several “hops” away without stacking many layers.

By fusing these, SAMBA learns **temporal dynamics** (what happens over time) and **spatial/relational structure** (how different features depend on each other). The goal is to predict future stock price movements or returns using historical data that contains 82 features per day in the provided datasets.

---

## 2) Repository Structure at a Glance

- `main.py`: The main driver script. Loads configuration, prepares data, builds the model, trains, evaluates, and writes results.
- `paper_config.py`: Stores the exact hyperparameters and dataset info used in the original paper.
- `config/`: Data classes for model and training settings. Helps keep parameters organized.
- `models/`: The neural network parts—Mamba backbone, graph layers, normalization, and the combined SAMBA model.
- `utils/`: Helper code for data loading, logging, metrics, and common utilities.
- `trainer/`: A training class that handles epochs, validation, early stopping, saving the best model, and testing.
- `test_system.py`: A simple smoke-test file to verify that the pieces can be constructed and a forward pass works.
- `Dataset/`: Where CSV data files live. The code expects three specific files when following the paper.
- `README.md`: The shorter, original readme.
- `requirements.txt`: Python dependencies.
- `abc.PNG`: An image used in the original README.

This layout keeps related tasks grouped: configuration in `config/`, models in `models/`, data and metrics in `utils/`, and training logic in `trainer/`. You can tweak pieces in isolation without digging through a single giant script.

---

## 3) Big Picture Workflow

Here is the lifecycle of a typical training run from start to finish:

1. **Configuration**: `main.py` calls `get_paper_config()` from `paper_config.py` to load default hyperparameters that match the paper. It also loads dataset metadata with `get_dataset_info()`.
2. **Data Preparation**: The script checks for the `Dataset/` folder and the default NASDAQ file. `prepare_data()` in `utils/data_utils.py` reads the CSV, cleans it, normalizes values, builds sliding windows of length `lag` (default 5), and constructs labels for a prediction horizon of `horizon` (default 1).
3. **Model Construction**: Using the actual number of features discovered in the CSV, `main.py` sets `model_args.vocab_size` and creates a `SAMBA` model. The model includes a Mamba backbone to learn temporal patterns and a graph convolution head to learn relationships between features.
4. **Training Setup**: The code initializes random seeds for reproducibility, chooses a loss function (MAE by default), sets up an Adam optimizer, and optionally builds a learning-rate scheduler.
5. **Training Loop**: The `Trainer` class runs epochs. For each epoch, it loops over batches, computes loss, backpropagates, clips gradients if requested, logs progress, runs validation, tracks the best model, and uses early stopping if validation stops improving.
6. **Testing and Metrics**: After training, the best model is evaluated on the test set. Predictions and targets are inverse-transformed back to the original scale. Financial-style metrics such as Information Coefficient (IC) and Rank Information Coefficient (RIC) are computed along with MAE and RMSE.
7. **Saving Results**: Metrics are printed to the console and appended to `samba_results.txt`. The best model weights are saved to `best_model.pth` if debug mode is off.

Throughout this process, logging keeps you updated. The code assumes a CUDA-capable GPU by default but can be adapted for CPU.

---

## 4) Data Handling Explained Slowly

### 4.1 Input CSV Format

The expected CSVs (three examples are supplied via the paper’s Kaggle link) have:

- A `Date` column used as the index.
- A `Name` column marking which market the row belongs to (e.g., NASDAQ).
- A `Price` column containing the price used for computing the binary target.
- 79+ other feature columns, leading to 82 total features in the paper.

### 4.2 Preprocessing Steps

`prepare_data()` in `utils/data_utils.py` performs the following:

1. **Read CSV** with `pandas.read_csv`, setting `Date` as the index and parsing dates.
2. **Remove the `Name` column** because it is just an identifier.
3. **Create a `Target` column**: compute the percentage change in `Price` and shift by one day to see the next day. Label as 1 if the next day is up, else 0. Drop rows with missing values produced by the shift.
4. **Convert to numpy** with `to_numpy()` for easier manipulation.
5. **Normalize** using a simple Min–Max scaler (`MinMaxNorm01`). All values are scaled to `[0, 1]`. This keeps features on comparable scales.
6. **Windowing**: slide a window of length `window` (default 5). Each window of normalized features (excluding the first column) becomes an input sequence, and the target value(s) immediately after the window become the label sequence. Inputs are shaped `(window, feature_dim)`; labels are shaped `(predict, 1)`.
7. **Stack and Split**: sequences are stacked into tensors, then split into train/validation/test sets according to ratios specified in `TrainingConfig`. GPU tensors are created directly using `.cuda()`.
8. **DataLoaders**: wrap the tensors into PyTorch `DataLoader` objects for efficient batching. Shuffling is disabled by default to preserve sequence order.

### 4.3 Why Min–Max?

Min–Max scaling keeps all features in a 0–1 range, preventing any large-magnitude feature from dominating gradients. It is simple and works well for normalized technical indicators. The code uses the same min and max across train/val/test, which is a slight experimental simplification; for strictness, you could fit on train only.

### 4.4 Labels and Use Cases

The default label is a binary up/down indicator. You can modify `prepare_data()` to predict continuous returns or future prices. For example, you might change `Target` to `Price.shift(-1)` to predict raw next-day prices, or to `(Price.shift(-1) - Price)/Price` to predict returns.

---

## 5) The Model Architecture in Depth

SAMBA is composed of two primary parts: the **Mamba sequence backbone** and a **graph convolution head**. Let’s unpack each piece carefully and then see how they connect.

### 5.1 Mamba Backbone

The Mamba architecture belongs to the family of **state-space models (SSMs)**. An SSM keeps a hidden state that evolves over time according to learned dynamics and combines that state with the current input to produce outputs. In SAMBA:

- **Input Embedding**: A linear layer maps the raw features (`vocab_size` dimensions) into a hidden space of size `d_model`.
- **Stacked Blocks**: Several `ResidualBlock` instances (defined in `models/mamba.py`) are stacked. Each wraps a `MambaBlock` with a LayerNorm and residual connection.
- **Bidirectionality**: There are two sets of blocks (`layers` and `layers2`). One processes the sequence as-is; the other processes a reversed copy. Their outputs are combined so the model can use information from both past and future in the input window.
- **Selective Scan (inside each MambaBlock)**:
  - Projects the input to produce parameters for a continuous-time state-space representation (`A`, `B`, `C`, and `delta`).
  - Discretizes these parameters for the given time step and applies a scan (loop) across the sequence to update a hidden state and generate outputs.
  - Adds a skip term (`D`) to mix the original input into the output.
- **Residual Feed-Forward Tweaks**: Small feed-forward sequences (`self.lin`) help stabilize the combination of forward and backward streams.
- **Output Projection**: After all layers, a LayerNorm and linear head project back to the feature dimension.

The key idea is that the selective scan can capture long-range dependencies efficiently because it does not need pairwise attention between all time steps.

### 5.2 Graph Convolution Head

After the backbone processes the sequence, we have time-aware features. The graph head encourages the model to also respect **relationships between different features**:

- **Learnable Embeddings and Gaussian Kernel**: A learnable adjacency embedding (`self.adj`) is used to create an adjacency matrix with a Gaussian kernel. The kernel converts distances between embeddings into similarity scores. A learnable `gamma` controls how sharply the kernel decays. Dropout is applied to the adjacency for regularization, and rows are normalized via softmax so that each node’s outgoing weights sum to 1.
- **Chebyshev Supports**: The head builds a set of Chebyshev polynomial supports `[I, A, 2A*A_prev - A_prev_prev, ...]` up to order `cheb_k`. These supports represent neighbors multiple hops away without stacking many graph layers.
- **Weight and Bias Pools**: Weights and biases are pooled (conditioned) on the node embeddings. This means each node can have slightly different filter weights.
- **Convolution Operation**: The code uses `torch.einsum` to apply the supports to the backbone output, multiply by the pooled weights, add biases, and produce an output for each node.
- **Final Projection**: A linear layer reduces the node dimension to a single output per node and per timestep.

### 5.3 Why Combine These?

Time structure matters because prices depend on recent history. Feature relationships matter because signals like momentum, volume, and cross-market indicators influence each other. Combining Mamba and GNN layers lets the model learn both simultaneously rather than ignoring either temporal or relational cues.

---

## 6) Training Strategy and Evaluation

### 6.1 Hyperparameters

All core hyperparameters live in `ModelArgs` (model size) and `TrainingConfig` (training behavior). The paper defaults set:

- Hidden size (`d_model`) of 32 and 3 layers.
- Input window (`lag`) of 5 and prediction horizon (`horizon`) of 1.
- Chebyshev order (`cheb_k`) of 3.
- Learning rate 0.001 with decay milestones at 40, 70, and 100 epochs.
- Early stopping patience of 200 epochs.

### 6.2 Loss Choices

`main.py` supports:

- **MAE (L1)**: Default. Robust to outliers and straightforward for regression-like tasks.
- **MSE (L2)**: Punishes large errors more. Might be useful if you care about big mistakes.
- **Masked MAE**: Optionally uses a scaler to inverse-transform predictions and labels, then masks values below a threshold. Useful when some labels are invalid or padded.

### 6.3 Optimizer and Initialization

Adam is used with default beta values (PyTorch defaults). Weights are initialized with Xavier uniform for multi-dimensional parameters and simple uniform for biases to start the model in a balanced state.

### 6.4 Learning Rate Decay

If enabled, a multi-step scheduler multiplies the learning rate by 0.1 at 50%, 70%, and 90% of the total epochs. This often helps models converge by taking smaller steps later in training.

### 6.5 Early Stopping

The `Trainer` tracks validation loss. If it does not improve for `early_stop_patience` epochs, training stops to prevent overfitting and wasted compute. The best model weights are saved (when not in debug mode).

### 6.6 Metrics

During and after training, the code computes:

- **MAE** and **RMSE** on predicted returns (after inverse scaling).
- **Information Coefficient (IC)**: Pearson correlation between predicted returns and true returns.
- **Rank Information Coefficient (RIC)**: Spearman-like rank correlation between predictions and ground truth for the first feature column. Useful for ranking-based strategies.

Metrics are printed and appended to `samba_results.txt` for record keeping.

---

## 7) File-by-File Guided Tour (Narrative)

### 7.1 `config/model_config.py`

Defines two `@dataclass` classes:

- `ModelArgs`: stores architecture hyperparameters like hidden size, number of layers, sequence lengths, state-space settings, and convolution parameters. It computes `d_inner` as `expand * d_model` and picks `dt_rank` automatically if you pass `'auto'`.
- `TrainingConfig`: stores dataset split ratios, model dimensions for graph parts, training loop parameters (epochs, batch size, learning rate, decay settings), early stopping, gradient clipping, loss selection, and logging settings. The `to_dict()` method produces a plain dictionary for compatibility with parts of the code expecting a dict.

### 7.2 `paper_config.py`

Contains `get_paper_config()` to build `ModelArgs` and `TrainingConfig` instances that mirror the published paper. Also includes `get_dataset_info()` returning metadata for NASDAQ, NYSE, and DJIA files, and `print_paper_info()` for a friendly console summary.

### 7.3 `models/normalization.py`

Implements `RMSNorm`, a variant of Layer Normalization that scales by the root mean square of activations plus a small epsilon. It keeps a learnable `weight` per feature dimension so the model can adjust the normalized values.

### 7.4 `models/mamba_block.py`

Implements one Mamba block:

- Projects inputs into two streams: one for the main path and one for gating/residual control.
- Applies depthwise 1D convolution to the main path to capture local temporal patterns.
- Applies SiLU activation and uses a sigmoid gate to mix with the residual projection.
- Computes state-space parameters `A`, `B`, `C`, and `delta`, discretizes them, and runs a selective scan across the sequence to update a hidden state and generate outputs.
- Adds a skip term scaled by `D` to mix the original input into the output.
- Projects the result back to the model dimension.

### 7.5 `models/mamba.py`

Builds the multi-layer Mamba model:

- Embeds input features into hidden size.
- Maintains two parallel lists of residual-wrapped `MambaBlock`s: one processes the sequence forward, the other processes a reversed sequence, giving bidirectional context.
- Combines forward and reversed outputs with the current residual after each layer.
- Adds small per-layer feed-forward projections (`self.lin`) to stabilize training across the sequence dimension.
- After all layers, applies LayerNorm and a linear head to return logits shaped like the feature dimension.
- Includes a `from_pretrained` helper for loading HuggingFace-style checkpoints (not used elsewhere in this repo, but illustrative).

### 7.6 `models/graph_layers.py`

Provides two graph convolution options:

- `gconv`: Learns an adjacency matrix from node embeddings, builds Chebyshev polynomial supports, and applies pooled weights and biases per node using tensor contractions.
- `AVWGCN`: Uses adaptive vertex-wise embeddings to build supports and applies per-node weights. It is an alternative adaptive graph convolution block.

### 7.7 `models/samba.py`

Combines Mamba and graph convolution:

- Runs input through the Mamba backbone to learn temporal representations.
- Builds an adaptive adjacency matrix with a Gaussian kernel over learnable node embeddings, applies dropout, and row-normalizes with softmax.
- Builds Chebyshev supports up to `cheb_k`.
- Applies graph convolution using weight and bias pools conditioned on embeddings.
- Projects the result to one output per node per timestep.

### 7.8 `utils/data_utils.py`

Handles data loading and preprocessing:

- `MinMaxNorm01` implements fit/transform/inverse_transform for scaling to [0, 1].
- `data_loader` wraps tensors into PyTorch `DataLoader` objects, automatically choosing GPU or CPU tensor types.
- `prepare_data` reads a CSV, builds the `Target` column, normalizes, creates sliding windows, splits into train/val/test, moves tensors to GPU, and returns loaders along with the scaler and the feature count.

### 7.9 `utils/logger.py`

Defines `get_logger`, which creates a logger that always prints to console and, when not in debug mode, also writes to `run.log`. It sets timestamp formats and log levels for clarity.

### 7.10 `utils/metrics.py`

Defines many metrics:

- Regression errors: MAE, MSE, RMSE, RRSE, MAPE, SMAPE, MARE.
- Bias measures: PNBI and oPNBI.
- Correlations: Pearson (`pearson_correlation`) and rank-based (`rank_information_coefficient`).
- `All_Metrics` is a convenience wrapper returning MAE, RMSE, and RRSE together.

### 7.11 `utils/model_utils.py`

Utility helpers:

- `init_seed` sets seeds and forces deterministic CuDNN behavior for reproducibility.
- `init_device` toggles CUDA/CPU flags and selects GPU based on a device string.
- `init_optim` builds an Adam optimizer.
- `init_lr_scheduler` builds a multi-step LR scheduler (note the attribute names expected by this helper differ slightly from `TrainingConfig`, so the repo uses a scheduler built directly in `main.py` instead).
- `print_model_parameters` counts and optionally lists model parameters.
- `get_memory_usage` returns GPU memory usage stats.
- `save_model` saves the entire model object to disk.

### 7.12 `trainer/trainer.py`

Defines the `Trainer` class:

- Stores model, loss, optimizer, data loaders, and optional scheduler.
- Handles logging setup.
- `train_epoch` runs one training epoch, logs progress, optionally clips gradients, and steps the scheduler.
- `val_epoch` evaluates on validation data and logs average loss.
- `train` orchestrates epochs, tracks the best validation loss, applies early stopping, saves the best model (when not in debug), and finally tests the best weights.
- `test` can load a checkpoint, run the model on a loader, and compute metrics.
- `_compute_sampling_threshold` is a helper for scheduled sampling probabilities (not used in current training loop but kept for completeness).

### 7.13 `main.py`

Orchestrates everything:

- Loads configs and dataset info.
- Checks dataset presence and loads data.
- Updates `vocab_size` and config with discovered feature count.
- Builds and initializes the SAMBA model.
- Chooses loss, optimizer, and (optionally) LR scheduler.
- Uses `Trainer` to train and then test.
- Converts outputs back to original scale, computes returns, and then computes MAE, RMSE, IC, and RIC.
- Saves metrics to `samba_results.txt` and prints a summary.

### 7.14 `test_system.py`

Smoke tests:

- Verifies config classes construct correctly.
- Checks seed initialization.
- Creates a small model and runs a forward pass on random data to confirm shapes and connectivity.

---

## 8) Gentle Explanations of Core Concepts

### 8.1 State-Space Models (SSMs)

An SSM describes how a hidden state `h` evolves over time based on the previous state and the current input. In continuous time, this involves differential equations with matrices `A`, `B`, `C`, and `D`. The Mamba block learns these parameters and then **discretizes** them for the specific time step so it can process digital sequences. The **selective scan** is simply iterating through the sequence, updating `h` at each step using the discretized parameters, and computing an output. Because the update uses matrix multiplications and simple recurrences, it can be faster than attention for long sequences.

### 8.2 Graph Convolution with Chebyshev Polynomials

Graphs capture relationships between entities. A graph convolution aggregates information from a node’s neighbors. Chebyshev polynomials provide a way to approximate filters on the graph without explicitly computing high powers of the adjacency matrix. Starting with `T0 = I` and `T1 = A`, you build `T_k = 2 * A * T_{k-1} - T_{k-2}`. Each `T_k` represents reaching neighbors `k` hops away. Using these supports, the model can mix information from increasingly distant nodes.

### 8.3 Min–Max Scaling

Scaling numbers to `[0, 1]` makes optimization easier because gradients are not dominated by a handful of very large numbers. It is also easy to invert, so predictions can be mapped back to the original units after training.

### 8.4 Early Stopping

Early stopping watches validation performance. If validation loss stops improving, the model might be starting to memorize training data rather than learning general patterns. Stopping early saves time and usually improves generalization.

### 8.5 Information Coefficient (IC)

IC is the Pearson correlation between predicted returns and true returns. If IC is high and positive, the model’s predictions move in the same direction as the actual returns, which is desirable for trading signals.

### 8.6 Rank Information Coefficient (RIC)

RIC is similar to Spearman’s rank correlation. It checks whether the ranking order of predictions matches the ranking order of true outcomes. This is useful when the goal is to rank stocks by expected performance rather than predict exact values.

---

## 9) Extending and Customizing the Code

Here are practical ways you might modify the codebase and what to watch for:

1. **Change the prediction target**: Modify the `Target` creation in `prepare_data()` to predict returns, prices, or multi-step horizons. Ensure that the output dimension in the model (`seq_out`) matches your new label shape.
2. **Use a different dataset**: Drop a new CSV with the same column structure into `Dataset/` and update `dataset_file` in `main.py`. If feature counts change, the code will adjust `vocab_size` automatically based on the data.
3. **Adjust sequence length**: Change `lag` or `horizon` in `TrainingConfig` or directly in `main.py`. Longer windows capture more history but increase computation.
4. **Tune model size**: Increase `d_model` or `n_layer` in `ModelArgs` for a bigger model. Be aware this increases compute and memory requirements.
5. **Change graph depth**: Modify `cheb_k` to look further in the graph. Higher values add cost but let information travel more hops.
6. **Swap loss function**: Use MSE or a custom loss if MAE is not suitable. Ensure the loss matches the scale and type of your labels.
7. **CPU-only runs**: Replace `.cuda()` calls with `.to(device)` and pass `device='cpu'` in `TrainingConfig`. Also, adjust `data_loader` to not force CUDA tensors.
8. **Normalization strategy**: Fit the Min–Max scaler on training data only for stricter experimental protocols. Save the scaler to reuse during inference.
9. **Logging**: Set `debug=False` to enable file logging and model checkpoint saving during longer runs.

---

## 10) Common Pitfalls and How to Avoid Them

- **Missing dataset files**: The code will stop early if the expected CSVs are not in `Dataset/`. Make sure the folder exists and filenames match exactly.
- **GPU assumptions**: Many tensors are moved to CUDA directly. Running on CPU without changes will cause errors. Update `.cuda()` calls if you do not have a GPU.
- **Label leakage**: Because the Min–Max scaler is fit on the whole dataset, validation/test information influences scaling. For rigorous experiments, fit only on training data.
- **Gradient explosion**: A safeguard stops training if loss exceeds `1e6`. If you encounter this, try reducing learning rate or enabling gradient clipping.
- **Scheduler attributes**: The helper in `model_utils.py` expects different attribute names than `TrainingConfig` provides. The main script builds its own scheduler to avoid mismatch. If you reuse `init_lr_scheduler`, align the attribute names.
- **Sequence lengths**: Ensure `seq_in` and `lag` stay in sync. Mismatches can lead to shape errors when building the model.

---

## 11) Example Walkthrough of a Single Batch

To visualize what happens for one batch during training:

1. **Fetch batch**: A batch from the DataLoader contains `data` shaped `(batch_size, lag, num_features)` and `target` shaped `(batch_size, horizon, 1)`.
2. **Mamba embedding**: The batch goes through the embedding layer, producing `(batch_size, lag, d_model)`.
3. **Mamba blocks**: Each block transforms the sequence with selective scans, producing new hidden states for each time step. Residual connections keep information flowing.
4. **Bidirectional fusion**: Forward and backward passes are combined, so each time step is informed by both earlier and later steps within the input window.
5. **Graph head**: The fused output is permuted to `(batch, features, time)` for graph processing. The learned adjacency is built, Chebyshev supports are computed, and graph convolution aggregates information across features.
6. **Projection**: The graph output is projected down to one value per node per timestep, resulting in shape `(batch, horizon, features)` (after permutation in code).
7. **Loss**: MAE compares these predictions to the `target`. Gradients flow back through the graph head and into the Mamba backbone.

This happens for every batch in every epoch until early stopping or the epoch limit.

---

## 12) Testing and Sanity Checks

`test_system.py` provides lightweight checks:

- Building `ModelArgs` and `TrainingConfig` to ensure derived fields like `d_inner` and `dt_rank` compute correctly.
- Creating a small SAMBA model and running a forward pass with random data to verify shapes and connectivity.
- Seeding to ensure reproducibility functions do not error.

These tests do not replace full unit tests but act as quick smoke tests after modifying code.

---

## 13) Notes on Efficiency and Scalability

- **Sequence length**: Mamba is designed to be efficient on longer sequences compared to transformers because the selective scan avoids quadratic attention. Here, sequences are short (lag=5), so performance is dominated more by graph operations and I/O.
- **Graph operations**: Chebyshev polynomial generation scales with `cheb_k` and the square of the number of nodes. With 82 nodes, this is manageable. If you greatly increase the node count, consider sparsifying the adjacency or reducing `cheb_k`.
- **Batch size**: Default batch size is 32. Larger batches may improve GPU utilization but can increase memory use. Monitor GPU memory and adjust accordingly.
- **CUDA vs CPU**: Most operations are written with CUDA in mind. Running on CPU will be slower; ensure tensors and models are moved to CPU consistently to avoid device mismatch errors.

---

## 14) How to Interpret Outputs for Finance Tasks

The default output shape after graph projection is `(batch, horizon, features)`. By default, the labels correspond to the `Price` column (first column after removing `Name`), shaped `(batch, horizon, 1)`. Depending on how you define `Target`:

- If `Target` is binary (up/down), the raw outputs are continuous numbers; you can threshold them to get class predictions or apply a sigmoid for probabilities.
- If `Target` is a continuous return, MAE and RMSE directly measure prediction error in return units.
- IC and RIC are correlation-based and help evaluate whether the model’s signals are directionally correct, which is often more important for trading than exact magnitudes.

When using predictions for trading strategies, always consider transaction costs, slippage, risk management, and backtesting on unseen data.

---

## 15) Adapting for Other Domains

Although the repository targets stock data, the architecture can be applied to other sequence-plus-graph problems:

- **Traffic forecasting**: Nodes are sensors on roads; sequences are speed/flow readings.
- **Energy grids**: Nodes are meters; edges represent grid connections.
- **Wearable signals**: Nodes are different sensors on a person; sequences are time series readings.
- **Recommendation systems**: Nodes could be items/users; sequences could be interaction histories.

To adapt:

1. Replace `prepare_data()` with a loader appropriate for your domain and set `vocab_size` to your feature/node count.
2. Decide what `Target` represents (regression vs classification).
3. Adjust `lag`, `horizon`, and `cheb_k` as needed.
4. Consider different normalization (e.g., z-score) depending on feature distributions.

---

## 16) Practical Troubleshooting Checklist

- **Shape mismatches**: Print shapes at key points (after embedding, after Mamba blocks, before and after graph convolution) to ensure they match expectations. Mismatches often occur when changing `lag`, `horizon`, or feature counts.
- **Device errors**: If you see errors like “Expected object on device cuda:0 but got cpu”, ensure all tensors and the model are on the same device. Replace `.cuda()` with `.to(device)` to centralize control.
- **NaN losses**: Check for divisions by zero in normalization, ensure no invalid values in the CSV (e.g., non-numeric strings), and consider lowering learning rate.
- **Slow training**: Reduce batch size, decrease `cheb_k`, or limit the number of epochs. Profile data loading to ensure the DataLoader is not the bottleneck.
- **Overfitting**: Increase validation ratio, use early stopping (already enabled), add dropout to the model (currently used only in adjacency), or reduce model size.

---

## 17) Glossary of Symbols (as used in code comments)

- `b`: batch size (number of sequences processed together).
- `l`: sequence length (number of time steps per sequence).
- `d_model`: hidden dimension size inside the Mamba backbone.
- `d_inner`: expanded inner dimension computed from `expand * d_model`.
- `n`: number of state dimensions in the selective scan.
- `vocab_size`: number of input features (graph nodes).
- `cheb_k`: Chebyshev polynomial order (graph hop depth).
- `lag`: number of past steps used as input.
- `horizon`: number of future steps predicted.

These symbols appear in code comments to keep shape reasoning compact.

---

## 18) Recommendations for Future Improvements

- **CPU safety**: Replace hard-coded `.cuda()` calls with device-aware `.to(device)` to support CPU runs without modification.
- **Scaler fit scope**: Fit Min–Max on the training set only, store the scaler, and reuse it for validation/test and inference.
- **Config unification**: Align attribute names between `TrainingConfig` and `init_lr_scheduler` so the helper can be reused without confusion.
- **Unit tests**: Expand `test_system.py` with assertions that verify output shapes, loss decreases across a few steps, and metrics behave as expected on simple synthetic data.
- **Logging**: Add TensorBoard or CSV logging of losses and metrics per epoch for easier monitoring.
- **Inference script**: Provide a lightweight script that loads `best_model.pth`, processes new CSVs, and outputs predictions.

---

## 19) Quick Start Guide (Concrete Steps)

1. Install dependencies: `pip install -r requirements.txt`.
2. Download the CSVs from the linked Kaggle dataset into `Dataset/` with the exact filenames expected in `paper_config.py`.
3. Run `python main.py`. Watch the console for progress logs.
4. Check `samba_results.txt` for recorded metrics. If `debug=False`, also check `best_model.pth` for the saved weights.
5. Optionally run `python test_system.py` after making changes to ensure forward passes still work.

---

## 20) Closing Thoughts

SAMBA is a modular, research-oriented codebase that blends sequence modeling and graph learning to tackle stock prediction. The architecture can generalize to other domains that combine temporal dynamics with relational structure. The code now contains detailed line-by-line comments to demystify each step. With this document and the commented code, you can follow the journey from raw CSV data through preprocessing, model construction, training, evaluation, and result saving. Feel free to tweak parameters, swap losses, and extend the data pipeline to suit your experiments. Remember that real-world trading requires careful risk management, robust validation, and awareness of market frictions—use this model as a starting point for further exploration.

---

## 21) Mini “Paper to Code” Checklist

If you want to confirm that the implementation aligns with the published paper, here is a concrete checklist you can walk through:

- **Model depth and width**: Check that `d_model`, `d_state`, `expand`, and `n_layer` in `ModelArgs` match the paper’s ablation that produced the reported results. In this repo, defaults follow the reported best setting.
- **Input and output lengths**: Ensure `lag=5` and `horizon=1` are set, matching the paper’s use of short input windows and single-step prediction.
- **Graph kernel choice**: Verify that the Gaussian kernel adjacency and Chebyshev order `cheb_k=3` are used; these match the adaptive graph-learning approach described.
- **Optimizer and schedule**: Confirm Adam with initial learning rate 0.001 and multi-step decay at 40/70/100 epochs. This aligns with the training recipe from the experiments section.
- **Metrics**: Compare the IC and RIC computations to the paper’s definitions. They follow the standard Pearson and Spearman-style formulas as described, so values should be comparable when using the same data splits.
- **Early stopping**: Make sure early stopping patience of 200 is honored. It was used in the paper to prevent overfitting during long training runs.

Walking through this list can reassure you that results produced by this code are faithful to the publication. If you intentionally deviate from any item (for example, trying a deeper model or a larger `cheb_k`), note the change so you can interpret differences in metrics correctly.

---

_End of comprehensive walkthrough._
