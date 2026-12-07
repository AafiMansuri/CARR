#!/bin/sh
# Render poster.html to the M2 submission file: 40in x 27in landscape at 250 PPI
# (10000 x 6750 px), JPG under 15 MB. Needs Google Chrome (headless) and macOS sips.
#   uv run python scripts/make_figures.py --split test --allow-test --poster   # figures first
#   sh poster/render.sh
set -e
cd "$(dirname "$0")"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless=new --disable-gpu --hide-scrollbars --allow-file-access-from-files \
  --window-size=4000,2700 --force-device-scale-factor=2.5 --virtual-time-budget=8000 \
  --screenshot="$PWD/carr_poster.png" "file://$PWD/poster.html" 2>/dev/null
sips -s format jpeg -s formatOptions 88 -s dpiWidth 250 -s dpiHeight 250 carr_poster.png --out carr_poster.jpg >/dev/null
rm carr_poster.png
sips -g pixelWidth -g pixelHeight -g dpiWidth carr_poster.jpg | tail -3
ls -lh carr_poster.jpg | awk '{print "size", $5}'
