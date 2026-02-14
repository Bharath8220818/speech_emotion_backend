#!/bin/bash

# Speech Emotion Recognition - Deep Learning Training Script
# One-click training pipeline for CNN model on Mel Spectrograms

set -e  # Exit on any error

echo "============================================"
echo "🚀 Sentix AI - Deep Learning Model Training"
echo "============================================"
echo ""

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "❌ Python not found. Please install Python 3.8+"
    exit 1
fi

# Step 1: Install dependencies
echo "📦 Step 1: Installing dependencies..."
pip install -q -r requirements.txt
echo "✅ Dependencies installed"
echo ""

# Step 2: Prepare data
echo "🎵 Step 2: Preparing spectrogram cache..."
python models/preprocess_dl.py --data-dir data --cache-dir data/processed
echo "✅ Spectrogram cache ready"
echo ""

# Step 3: Train CNN
echo "🤖 Step 3: Training CNN model (this may take 10-30 minutes)..."
EPOCHS=${EPOCHS:-50}
BATCH_SIZE=${BATCH_SIZE:-32}

EPOCHS=$EPOCHS BATCH_SIZE=$BATCH_SIZE python models/train_cnn.py
echo "✅ Model training complete"
echo ""

# Step 4: Summary
echo "============================================"
echo "✨ Training Pipeline Complete!"
echo "============================================"
echo ""
echo "📊 Model Details:"
echo "  • Location: backend/models/model.keras"
echo "  • Input: 128x128 Mel Spectrogram"
echo "  • Output: 8 emotions (neutral, calm, happy, sad, angry, fearful, disgusted, surprised)"
echo "  • Expected Accuracy: 78-85%"
echo ""
echo "📈 Next Steps:"
echo "  1. Monitor training: tensorboard --logdir backend/logs/"
echo "  2. Test API: python backend/test_api.py"
echo "  3. Deploy: git push (Railway will auto-rebuild)"
echo ""
echo "🎉 Ready to deploy!"
echo "============================================"
