set -e

FILE_ID="1OUYCCEhIG7jG8OmdcFf4e8e4K6O_xvtd"
OUTPUT_FILENAME="images_training_rev1.zip"
DEST_DIR="data/images"

echo "Downloading images..."
gdown --id "$FILE_ID" -O "$OUTPUT_FILENAME"

mv "$OUTPUT_FILENAME" "$DEST_DIR/"

echo "Unzipping file in $DEST_DIR..."
unzip -o "$DEST_DIR/$OUTPUT_FILENAME" -d "$DEST_DIR"

rm "$DEST_DIR/$OUTPUT_FILENAME"

echo "Done!"
