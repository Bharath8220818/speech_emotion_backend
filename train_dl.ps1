# Speech Emotion Recognition - Deep Learning Training Script (PowerShell)
# One-click training pipeline for CNN model on Mel Spectrograms

# Change to backend directory
$backendDir = "c:\Users\admin\Downloads\speech-emotion-website\backend"
Set-Location $backendDir

Write-Host "=========================================="
Write-Host "Sentix AI - Deep Learning Model Training"
Write-Host "=========================================="
Write-Host ""

# Check if Python is available
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "ERROR: Python not found. Please install Python 3.8+" -ForegroundColor Red
    exit 1
}

# Step 1: Install dependencies
Write-Host "Step 1: Installing dependencies..." -ForegroundColor Yellow
python -m pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install dependencies" -ForegroundColor Red
    exit 1
}
Write-Host "SUCCESS: Dependencies installed" -ForegroundColor Green
Write-Host ""

# Step 2: Prepare data
Write-Host "Step 2: Preparing spectrogram cache..." -ForegroundColor Yellow
python models/preprocess_dl.py --data-dir data --cache-dir data/processed
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to prepare spectrograms" -ForegroundColor Red
    exit 1
}
Write-Host "SUCCESS: Spectrogram cache ready" -ForegroundColor Green
Write-Host ""

# Step 3: Train CNN
Write-Host "Step 3: Training CNN model..." -ForegroundColor Yellow
$EPOCHS = if ($env:EPOCHS) { $env:EPOCHS } else { 50 }
$BATCH_SIZE = if ($env:BATCH_SIZE) { $env:BATCH_SIZE } else { 32 }

$env:EPOCHS = $EPOCHS
$env:BATCH_SIZE = $BATCH_SIZE
python models/train_cnn.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Training failed" -ForegroundColor Red
    exit 1
}
Write-Host "SUCCESS: Model training complete" -ForegroundColor Green
Write-Host ""

# Step 4: Summary
Write-Host "=========================================="
Write-Host "Training Pipeline Complete!"
Write-Host "=========================================="
Write-Host ""
Write-Host "Model Details:" -ForegroundColor Yellow
Write-Host "  Location: backend/models/model.keras"
Write-Host "  Input: 128x128 Mel Spectrogram"
Write-Host "  Output: 8 emotions"
Write-Host "  Expected Accuracy: 78-85%"
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "  1. Monitor training: tensorboard --logdir backend/logs/"
Write-Host "  2. Test API: python backend/test_api.py"
Write-Host "  3. Deploy: git push"
Write-Host ""
Write-Host "Ready to deploy!" -ForegroundColor Green
Write-Host "=========================================="
