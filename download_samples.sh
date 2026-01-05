#!/bin/bash
# Download sample fall detection videos for testing

echo "====================================================="
echo "  Fall Detection - Sample Video Downloader"
echo "====================================================="
echo ""
echo "This script downloads sample videos for testing."
echo "Videos are from public domain sources."
echo ""

# Create videos directory
mkdir -p videos/samples
cd videos/samples

echo "Downloading sample videos..."
echo ""

# Sample 1: Person falling (if available)
echo "Note: You need to provide your own test videos."
echo ""
echo "Recommended sources for test videos:"
echo "  1. Record your own videos"
echo "  2. Use stock video sites (Pexels, Pixabay)"
echo "  3. Search for 'fall detection dataset' videos"
echo ""
echo "Place your test videos in: videos/samples/"
echo ""

# Create a README in the samples folder
cat > README.txt << 'EOF'
Sample Videos for Fall Detection Testing
=========================================

Place your test videos here.

Recommended video characteristics:
- Resolution: 640x480 or higher
- FPS: 25-30
- Format: MP4, AVI, MOV
- Content: Person walking, falling, sitting, lying

Good test scenarios:
1. Person standing then falling
2. Person sitting down (should NOT trigger)
3. Person lying down intentionally (should NOT trigger)
4. Person bending over (should NOT trigger)
5. Actual fall scenarios

Test videos can be obtained from:
- Your own recordings
- Pexels.com (search: "person falling", "elderly fall")
- Pixabay.com
- Fall detection research datasets
EOF

echo "Created: videos/samples/README.txt"
echo ""
echo "Please place your test videos in: videos/samples/"
echo "Then run: python demo.py --video videos/samples/your_video.mp4"
echo ""

