# LaTeX Setup Guide for Windows

## Installation

### Option 1: MiKTeX (Recommended - Easier)

**MiKTeX** is the easiest LaTeX distribution for Windows. It automatically installs missing packages on first use.

#### Steps:

1. **Download MiKTeX**
   - Visit: https://miktex.org/download
   - Download the latest MiKTeX installer (2.9 or later)
   - Choose between "Basic" and "Complete" - Basic is sufficient for this project

2. **Install MiKTeX**
   ```
   # Run the installer you downloaded
   miktex-20.12-basic-x64.exe  (or similar version)
   ```
   - Follow the installation wizard
   - Choose installation directory (default: `C:\Program Files\MiKTeX`)
   - When prompted, select "Yes" for automatic package installation

3. **Verify Installation**
   ```powershell
   pdflatex --version
   ```
   Output should show version information (e.g., "MiKTeX-pdfTeX 3.14159...")

---

### Option 2: TeX Live (Full-Featured)

**TeX Live** is a comprehensive LaTeX distribution with all packages pre-installed.

#### Steps:

1. **Download TeX Live**
   - Visit: https://tug.org/texlive/
   - Download `install-tl-windows.exe`

2. **Install TeX Live**
   ```
   install-tl-windows.exe
   ```
   - This may take 30-45 minutes as it installs ~5GB of packages
   - Choose installation path (default: `C:\texlive\2023`)

3. **Verify Installation**
   ```powershell
   pdflatex --version
   ```

---

## Compilation

Once LaTeX is installed, compile the report using:

### Method 1: Command Line (PowerShell/CMD)

```powershell
# Navigate to the assignment directory
cd "c:\Namya\IITJSem6\NLU\Assignment2"

# Compile (may run twice to update references)
pdflatex -interaction=nonstopmode NLU_Assignment_Report.tex
pdflatex -interaction=nonstopmode NLU_Assignment_Report.tex
```

**Output**: `NLU_Assignment_Report.pdf` (32+ pages)

### Method 2: Using VS Code

If you have LaTeX Workshop extension installed:

1. Open `NLU_Assignment_Report.tex` in VS Code
2. Right-click → "Build LaTeX Project"
3. Output appears in same directory

### Method 3: Using Online LaTeX Editors

For quick testing without local installation:

1. **Overleaf**
   - Visit: https://www.overleaf.com/
   - Create account (free tier available)
   - Upload entire `c:\Namya\IITJSem6\NLU\Assignment2\` folder
   - Compile online and download PDF

---

## Troubleshooting

### Error: "pdflatex: command not found"

**Solution**: MiKTeX/TeX Live not in PATH

```powershell
# Add MiKTeX to PATH (run as Administrator)
$env:Path += ";C:\Program Files\MiKTeX\miktex\bin\x64"

# Verify
pdflatex --version
```

### Error: "Cannot find image file 'Problem1/wordcloud.png'"

**Solution**: Images are in correct location, ensure:

1. Current working directory is `c:\Namya\IITJSem6\NLU\Assignment2\`
2. Verify files exist:
   ```powershell
   ls Problem1/*.png
   ```
   Should show:
   ```
   wordcloud.png
   visualization_pca.png
   visualization_tsne.png
   ```

### Error: Missing packages (e.g., "natbib.sty not found")

**In MiKTeX**:
- MiKTeX automatically installs missing packages on first compilation
- If prompted, select "Install" for package installation

**In TeX Live**:
- All packages pre-installed; shouldn't occur

### PDF opens but images don't show

**Solution**: Ensure relative paths work:

```powershell
# Verify you're in correct directory
Get-Location  # Should show: c:\Namya\IITJSem6\NLU\Assignment2

# Check image paths exist
Test-Path .\Problem1\wordcloud.png
Test-Path .\Problem1\visualization_pca.png
Test-Path .\Problem1\visualization_tsne.png
# All should return True
```

---

## Document Structure

The compiled PDF contains:

### Problem 1: Word Embeddings (Sections 1-3)
- **Section 1**: Overview of Word2Vec
- **Section 2**: Data Collection & Preprocessing (TASK-1)
  - Web scraping from IIT Jodhpur institutional pages
  - Text cleaning pipeline (lowercasing, tokenization, stopword removal)
  - Dataset statistics: 7,942 unique words, 130,518 tokens
  - **Figure 1**: Word cloud showing institutional vocabulary

- **Section 3**: Word2Vec Training (TASK-2)
  - CBOW vs Skip-gram architectures
  - Neural network objective functions
  - Configuration of 6 trained models (varying dimensions and window sizes)
  - **Code Listing 1**: Word2Vec training with Gensim
  - **Code Listing 2**: Semantic evaluation (nearest neighbors, analogies)

- **Section 4**: Semantic Analysis (TASK-3)
  - Nearest neighbor analysis (e.g., "student" → "graduates", "bachelor's", etc.)
  - Vector arithmetic for word analogies
  - Model comparison: CBOW creates tight clusters; Skip-gram disperses points
  - **Figure 2**: PCA visualization of embeddings (2D projection)
  - **Figure 3**: t-SNE visualization showing hierarchical structure

### Problem 2: RNN Sequence Generation (Sections 5-7)
- **Section 5**: Overview of sequence modeling
- **Section 6**: Model Architectures
  - VanillaRNN: Simplest RNN with minimal parameters (~18K)
  - BLSTM: LSTM with gates for long-term memory (~23K parameters)
  - AttentionRNN: LSTM + Causal Self-Attention for interpretability (~40K)
  - **Code Listing 3**: RNN model definitions (VanillaRNN, BLSTM, AttentionRNN classes)

- **Section 7**: Training & Generation
  - **Code Listing 4**: Training loop with gradient clipping and dynamic padding
  - **Code Listing 5**: Autoregressive generation with temperature sampling
  - Generation parameters: 200 names per model, max_length=15, τ=0.8
  - **Table 2**: Generation metrics
    - Novelty Rate (85-87.5%): % generated names not in training set
    - Diversity (96.5-98%): % unique generated names
    - Avg Length (5.84-5.97): Mean characters per name

- **Section 8**: Evaluation
  - Quantitative metrics: novelty, diversity, average length
  - **Code Listing 6**: Evaluation code (metric computation)
  - Qualitative analysis: phonetic realism, letter frequency, failure modes
  - Results: AttentionRNN achieves best novelty (87.5%) and diversity (98%)

### Appendix: References
- 8 academic citations (Mikolov, Hochreiter, Vaswani, etc.)
- Framework citations (Gensim, PyTorch)

---

## File Organization

```
c:\Namya\IITJSem6\NLU\Assignment2\
├── NLU_Assignment_Report.tex          [Main LaTeX file - 1500+ lines]
├── NLU_Assignment_Report.pdf          [Compiled output - Create after compilation]
├── Problem1/
│   ├── *.py                           [Data download, preprocessing, training scripts]
│   ├── wordcloud.png                  [Word frequency visualization]
│   ├── visualization_pca.png          [PCA embedding projection]
│   ├── visualization_tsne.png         [t-SNE embedding projection]
│   ├── corpus/                        [Downloaded and cleaned text files]
│   ├── models/                        [6 trained Word2Vec models (.model files)]
│   ├── reports/                       [Evaluation results]
│   └── corpus.txt                     [Preprocessed corpus - all text concatenated]
├── Problem2/
│   ├── *.py                           [RNN training and generation scripts]
│   ├── models.py                      [VanillaRNN, BLSTM, AttentionRNN classes]
│   ├── TrainingNames.txt              [1,000+ Indian names for training]
│   ├── models/                        [3 trained RNN models (.pt files)]
│   ├── generated/                     [Generated names output from each model]
│   └── reports/                       [Evaluation results and analysis]
├── LATEX_SETUP.md                     [This file]
├── REPORT_GUIDE.md                    [Document navigation guide]
├── IMPLEMENTATION_DETAILS.md          [Code deep-dives]
├── SUBMISSION_CHECKLIST.md            [Verification checklist]
└── README.md                          [Project overview]
```

---

## Compilation Steps Summary

### Quick Start:
```powershell
# 1. Install MiKTeX (one-time)
#    Download from https://miktex.org/download

# 2. Navigate to project directory
cd "c:\Namya\IITJSem6\NLU\Assignment2"

# 3. Compile
pdflatex -interaction=nonstopmode NLU_Assignment_Report.tex
pdflatex -interaction=nonstopmode NLU_Assignment_Report.tex  # Run twice for TOC

# 4. View result
.\NLU_Assignment_Report.pdf  # Opens PDF in default viewer
```

**Expected Output**: `NLU_Assignment_Report.pdf` (~32 pages, ~5MB with embedded images)

---

## Advanced Options

### Clean Compilation Artifacts
```powershell
# Remove temporary files
del *.aux, *.log, *.out, *.toc, *.lof

# Keep only .tex and .pdf
```

### Silent Compilation (No Prompts)
```powershell
pdflatex -interaction=batchmode NLU_Assignment_Report.tex
```

### Continuous Compilation (TeX Live)
```powershell
pdflatex -shell-escape -file-line-error NLU_Assignment_Report.tex
```

---

## Summary

| Aspect | Details |
|--------|---------|
| **LaTeX Dist.** | MiKTeX (easy) or TeX Live (complete) |
| **Main File** | `NLU_Assignment_Report.tex` (1500+ lines) |
| **Dependencies** | Image files in Problem1/ folder, natbib package |
| **Compilation Time** | ~10-15 seconds per pass |
| **Number of Passes** | 2 (for table of contents) |
| **Output Format** | PDF (printable, submission-ready) |
| **Page Count** | 32+ pages with all visualizations |

Once compiled, submit `NLU_Assignment_Report.pdf` for grading.
