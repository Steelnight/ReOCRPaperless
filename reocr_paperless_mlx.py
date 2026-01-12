#!/usr/bin/env python3
import os
import sys
import argparse
import requests
import tempfile
import shutil
import logging
from pathlib import Path
from PIL import Image
from pdf2image import convert_from_bytes

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Paperless-ngx Re-OCR Automation Script (macOS/MLX)")
    parser.add_argument("--url", required=True, help="Paperless-ngx API URL")
    parser.add_argument("--token", required=True, help="Paperless-ngx API Token")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Perform a dry run (default)")
    parser.add_argument("--wet-run", action="store_true", help="Perform a wet run (apply changes)")
    return parser.parse_args()

def main():
    args = parse_arguments()

    # Handle Wet-Run / Dry-Run logic
    if args.wet_run:
        args.dry_run = False
        logger.info("Running in WET run mode. Changes WILL be applied to Paperless.")
    else:
        logger.info("Running in DRY run mode. No changes will be applied to Paperless.")

    # Check for OCR imports (MinerU or PaddleOCR fallback)
    ocr_engine = None
    ocr_lib = None

    # Try MinerU first
    try:
        from mineru import MinerU
        logger.info("MinerU imported successfully.")
        ocr_lib = 'mineru'
    except ImportError:
        logger.warning("MinerU not found. Attempting to fallback to PaddleOCR...")
        try:
            from paddleocr import PaddleOCR
            logger.info("PaddleOCR imported successfully.")
            ocr_lib = 'paddleocr'
        except ImportError:
            logger.error("Neither MinerU nor PaddleOCR found.")
            logger.error("Please install one of the following:")
            logger.error("  pip install mineru (and mineru-vl-utils for MLX)")
            logger.error("  pip install paddleocr")
            logger.error("Also ensure 'poppler' is installed for pdf2image (e.g., 'brew install poppler').")
            sys.exit(1)

    # API Headers
    headers = {
        "Authorization": f"Token {args.token}",
        "Accept": "application/json; version=2"
    }

    # 1. Get Tag ID for "ReOCR"
    logger.info("Fetching 'ReOCR' tag ID...")
    try:
        response = requests.get(f"{args.url.rstrip('/')}/api/tags/?name__iexact=ReOCR", headers=headers)
        response.raise_for_status()
        tags = response.json().get('results', [])
        if not tags:
            logger.warning("Tag 'ReOCR' not found.")
            return
        reocr_tag_id = tags[0]['id']
        logger.info(f"Found 'ReOCR' tag ID: {reocr_tag_id}")
    except requests.RequestException as e:
        logger.error(f"Failed to fetch tags: {e}")
        sys.exit(1)

    # 2. Fetch Documents with Tag
    logger.info("Fetching documents tagged 'ReOCR'...")
    try:
        response = requests.get(f"{args.url.rstrip('/')}/api/documents/?tags__id__in={reocr_tag_id}", headers=headers)
        response.raise_for_status()
        documents = response.json().get('results', [])
        logger.info(f"Found {len(documents)} documents to process.")
    except requests.RequestException as e:
        logger.error(f"Failed to fetch documents: {e}")
        sys.exit(1)

    if not documents:
        logger.info("No documents to process. Exiting.")
        return

    # Initialize OCR Engine
    logger.info(f"Initializing OCR engine ({ocr_lib})...")
    try:
        if ocr_lib == 'mineru':
            # Assuming MinerU class usage based on search results
            # Note: Explicitly enabling OCR and setting languages.
            ocr_engine = MinerU(enable_ocr=True, languages=['en', 'de', 'fr', 'es'])
        elif ocr_lib == 'paddleocr':
            # Initialize PaddleOCR
            # use_angle_cls=True helps with rotated text
            # lang='en' - PaddleOCR supports multi-language, but 'en' or 'ch' are common bases.
            # Using 'en' as default, but can be adjusted.
            ocr_engine = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

    except Exception as e:
        logger.error(f"Failed to initialize OCR engine: {e}")
        sys.exit(1)

    # 3. Process Documents
    for doc in documents:
        doc_id = doc['id']
        title = doc['title']
        logger.info(f"Processing Document {doc_id}: {title}")

        try:
            # Download PDF
            download_url = f"{args.url.rstrip('/')}/api/documents/{doc_id}/download/"
            pdf_response = requests.get(download_url, headers=headers)
            pdf_response.raise_for_status()
            pdf_content = pdf_response.content

            # Process Images
            process_document(doc, pdf_content, ocr_engine, ocr_lib, args, headers, reocr_tag_id)

        except Exception as e:
            logger.error(f"Error processing document {doc_id}: {e}")
            continue

def process_document(doc, pdf_content, ocr_engine, ocr_lib, args, headers, reocr_tag_id):
    doc_id = doc['id']

    with tempfile.TemporaryDirectory() as temp_dir:
        # Convert PDF to Images
        logger.info(f"Converting PDF to images for doc {doc_id}...")
        try:
            images = convert_from_bytes(pdf_content)
        except Exception as e:
            logger.error(f"Failed to convert PDF to images: {e}")
            return

        aggregated_text = []

        for i, image in enumerate(images):
            page_num = i + 1
            # Resize Image
            # Calculate new height to maintain aspect ratio with width 1080
            width = 1080
            aspect_ratio = image.height / image.width
            height = int(width * aspect_ratio)

            resized_image = image.resize((width, height), Image.Resampling.LANCZOS)

            image_path = os.path.join(temp_dir, f"page_{page_num}.jpg")
            resized_image.save(image_path, "JPEG", quality=95)

            logger.info(f"Processing Page {page_num} (resized to {width}x{height})...")

            # Run OCR
            try:
                page_text = ""

                if ocr_lib == 'mineru':
                    result = ocr_engine.parse(image_path)

                    # Assume result is iterable or has a content method
                    if isinstance(result, list):
                        for block in result:
                            if hasattr(block, 'content') and block.content:
                                page_text += block.content + "\n"
                            elif isinstance(block, dict) and block.get('content'):
                                page_text += block['content'] + "\n"
                    elif hasattr(result, 'content'):
                         page_text = result.content
                    else:
                        # Fallback simple str
                        page_text = str(result)

                elif ocr_lib == 'paddleocr':
                    # PaddleOCR.ocr returns a list of lines
                    # result structure: [[[[x,y], [x,y]..], (text, confidence)], ...]
                    # Actually it returns a list of results (one per image if batch),
                    # but here we pass one image.
                    result = ocr_engine.ocr(image_path, cls=True)
                    if result and result[0]:
                        for line in result[0]:
                            if len(line) >= 2:
                                text_info = line[1] # (text, score)
                                if isinstance(text_info, tuple):
                                    page_text += text_info[0] + "\n"

                aggregated_text.append(f"\n\n--- Page {page_num} ---\n\n")
                aggregated_text.append(page_text)

            except Exception as e:
                logger.error(f"OCR failed for page {page_num}: {e}")

        full_text = "".join(aggregated_text)

        # Output Handling
        if args.dry_run:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, f"{doc_id}_{title_slug(doc['title'])}.md")
            with open(output_file, "w") as f:
                f.write(full_text)
            logger.info(f"[Dry-Run] Saved text to {output_file}")
        else:
            # Wet-Run: Patch Document
            logger.info(f"[Wet-Run] Updating document {doc_id} content...")
            patch_url = f"{args.url.rstrip('/')}/api/documents/{doc_id}/"
            patch_data = {"content": full_text}

            patch_resp = requests.patch(patch_url, json=patch_data, headers=headers)
            if patch_resp.status_code in [200, 204]:
                logger.info("Content updated successfully.")
                # Remove Tag
                delete_tag_url = f"{args.url.rstrip('/')}/api/documents/{doc_id}/tags/{reocr_tag_id}/"
                # Wait, the API to remove a tag usually involves PATCHing the tags list or DELETE on a specific endpoint?
                # Paperless-ngx API: PATCH /api/documents/{id}/ with list of tags is one way.
                # But to remove one tag, we need to get current tags and remove one.
                # There isn't a direct DELETE tag from doc endpoint in standard REST usually,
                # but Paperless might have one?
                # Usually: PATCH with new tags list.

                # Fetch current tags
                current_tags = doc.get('tags', [])
                if reocr_tag_id in current_tags:
                    new_tags = [t for t in current_tags if t != reocr_tag_id]
                    patch_tags_resp = requests.patch(patch_url, json={"tags": new_tags}, headers=headers)
                    if patch_tags_resp.status_code in [200, 204]:
                        logger.info("Tag 'ReOCR' removed.")
                    else:
                        logger.error(f"Failed to remove tag: {patch_tags_resp.text}")
            else:
                logger.error(f"Failed to update content: {patch_resp.text}")

def title_slug(title):
    return "".join(c if c.isalnum() else "_" for c in title)

if __name__ == "__main__":
    main()
