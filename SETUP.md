# Setup Instructions

## System Requirements

- **Python**: 3.8 or higher
- **OS**: Windows, macOS, or Linux
- **RAM**: Minimum 2GB (4GB recommended)
- **Disk Space**: ~500MB for dependencies

## Installation Steps

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/predictive-analytics.git
cd predictive-analytics
```

### Step 2: Create Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Why use virtual environment?**
- Isolates project dependencies
- Prevents conflicts with other projects
- Makes sharing easier
- Industry standard practice

### Step 3: Upgrade pip

**On Windows:**
```bash
python -m pip install --upgrade pip
```

**On macOS/Linux:**
```bash
python3 -m pip install --upgrade pip
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

**What gets installed:**
- pandas: Data manipulation and analysis
- numpy: Numerical computations
- scikit-learn: Machine learning algorithms
- statsmodels: Statistical and time-series modeling
- matplotlib: Data visualization
- seaborn: Statistical graphics
- jupyter: Interactive notebooks (optional)

### Step 5: Verify Installation

```bash
python predictive_analytics_project.py
```

**Expected output:**
```
🚀 Starting Predictive Analytics Pipeline...

1. Loading historical data...
2. Preprocessing and cleaning data...
3. Building regression models...
4. Building time-series model...
5. Generating forecasts...
6. Creating visualizations...
✓ Visualization saved as 'predictive_analytics_results.png'
7. Generating evaluation report...

[Detailed evaluation metrics will be printed]

✓ Forecast saved as 'forecast_results.csv'

✅ Pipeline completed successfully!
```

## Troubleshooting

### Issue: Python command not found

**Windows:**
```bash
# Try using python3
python3 predictive_analytics_project.py

# Or full path
C:\Users\YourUsername\AppData\Local\Programs\Python\Python39\python.exe predictive_analytics_project.py
```

**macOS/Linux:**
```bash
python3 predictive_analytics_project.py
```

### Issue: Module not found error

**Solution 1: Check virtual environment is activated**
```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

**Solution 2: Reinstall dependencies**
```bash
pip install --upgrade --force-reinstall -r requirements.txt
```

### Issue: Permission denied (Linux/macOS)

```bash
chmod +x predictive_analytics_project.py
python3 predictive_analytics_project.py
```

### Issue: Out of memory

- Close other applications
- The project uses ~500MB RAM during execution
- If still failing, check available disk space

## Development Setup

### For Jupyter Notebook Development

```bash
# Already included in requirements.txt
pip install jupyter ipython

# Start Jupyter
jupyter notebook
```

Create a new notebook to explore the data interactively.

### For Code Editing

**Recommended IDEs:**
- VS Code (Free, lightweight)
- PyCharm (Professional, feature-rich)
- Sublime Text (Fast, simple)
- Vim/Neovim (For terminal enthusiasts)

### For Git Configuration

```bash
# Set your Git identity (if not already done)
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Create a new branch for development
git checkout -b feature/improvement-name
```

## Running the Project

### Basic Run

```bash
python predictive_analytics_project.py
```

### Run with output logging

```bash
python predictive_analytics_project.py > output.log 2>&1
```

### Run specific parts only

Edit `predictive_analytics_project.py` and comment out sections in the `if __name__ == "__main__":` block.

## File Outputs

After running, you'll get:

1. **predictive_analytics_results.png**
   - 6-panel visualization dashboard
   - Shows models, predictions, and forecasts
   - Ready for presentations

2. **forecast_results.csv**
   - 12-month forecasts from all models
   - Format: Date, ARIMA_Forecast, Regression_Forecast, Ensemble_Forecast
   - Can be imported to Excel or BI tools

3. **Console output**
   - Data summary statistics
   - Model performance metrics
   - Key insights and recommendations

## Next Steps

1. **Explore the code**: Read through the Python script to understand implementation
2. **Modify parameters**: Try different model configurations in the code
3. **Use real data**: Replace synthetic data with actual historical data
4. **Customize forecasts**: Adjust the `periods=12` parameter for different forecast lengths
5. **Enhance visualizations**: Modify plotting code for your preferred style

## Updating Dependencies

To update all dependencies to latest compatible versions:

```bash
pip install --upgrade -r requirements.txt
```

To see installed package versions:

```bash
pip list
```

To check for outdated packages:

```bash
pip list --outdated
```

## Uninstalling

To remove the virtual environment and all dependencies:

**Windows:**
```bash
deactivate
rmdir /s venv
```

**macOS/Linux:**
```bash
deactivate
rm -rf venv
```

## Docker Setup (Optional)

For containerized deployment:

1. Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "predictive_analytics_project.py"]
```

2. Build and run:
```bash
docker build -t predictive-analytics .
docker run predictive-analytics
```

## Performance Tips

1. **Use PyPy** for faster execution (not all packages compatible)
2. **Enable parallel processing**: Already configured with `n_jobs=-1`
3. **Reduce data size** for testing: Modify `n_months` parameter
4. **Use SSD storage** for faster file I/O

## System-Specific Notes

### Windows
- Use PowerShell or CMD
- Path separators: Use `\` or `/`
- Long path issues: Enable long paths or move to shorter directory

### macOS
- May need to install Xcode Command Line Tools: `xcode-select --install`
- Use `python3` instead of `python`
- Homebrew recommended: `brew install python3`

### Linux
- Ubuntu/Debian: `sudo apt-get install python3-pip`
- Fedora/CentOS: `sudo dnf install python3-pip`
- Use `python3` instead of `python`

## Getting Help

1. Check `README.md` for project overview
2. Review code comments in `predictive_analytics_project.py`
3. Check Python/library documentation
4. Post issues on GitHub
5. Check existing issues for solutions

## Next: Running the Project

Once setup is complete, follow the instructions in `README.md` to run the project.

---

**Last Updated**: May 2026
