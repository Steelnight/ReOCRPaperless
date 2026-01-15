import os
import sys
import logging
import requests
import json
import tempfile
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

PAPERLESS_API_URL = os.getenv("PAPERLESS_API_URL")
PAPERLESS_API_TOKEN = os.getenv("PAPERLESS_API_TOKEN")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
TRIGGER_TAG_ID = os.getenv("TRIGGER_TAG_ID")

# Validation
if not all([PAPERLESS_API_URL, PAPERLESS_API_TOKEN, MISTRAL_API_KEY, TRIGGER_TAG_ID]):
    logger.error("Missing required environment variables. Please check your .env file.")
    sys.exit(1)

# Ensure URL format
if PAPERLESS_API_URL.endswith('/'):
    PAPERLESS_API_URL = PAPERLESS_API_URL[:-1]

try:
    TRIGGER_TAG_ID = int(TRIGGER_TAG_ID)
except ValueError:
    logger.error("TRIGGER_TAG_ID must be an integer.")
    sys.exit(1)


def get_headers():
    return {
        "Authorization": f"Token {PAPERLESS_API_TOKEN}"
    }


def get_documents_to_process():
    """Fetch documents from Paperless that have the trigger tag."""
    documents = []
    url = f"{PAPERLESS_API_URL}/documents/?tags__id__all={TRIGGER_TAG_ID}"

    while url:
        logger.info(f"Fetching documents from: {url}")
        try:
            response = requests.get(url, headers=get_headers())
            response.raise_for_status()
            data = response.json()

            documents.extend(data.get("results", []))
            url = data.get("next")  # Pagination

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching documents: {e}")
            break

    return documents


def download_document(download_url):
    """Download the original file from Paperless."""
    # Handle relative or absolute URLs
    if not download_url.startswith("http"):
        # Assuming relative URL from API root logic or provided directly
        # Paperless usually provides /api/documents/ID/download/
        # Check if download_url starts with /api/ or just /
        if download_url.startswith("/"):
             # PAPERLESS_API_URL usually ends with /api, so we might need to adjust
             base = PAPERLESS_API_URL.replace("/api", "")
             full_url = f"{base}{download_url}"
        else:
             full_url = f"{PAPERLESS_API_URL}/{download_url}"
    else:
        full_url = download_url

    logger.info(f"Downloading file from: {full_url}")
    try:
        response = requests.get(full_url, headers=get_headers(), stream=True)
        response.raise_for_status()

        # Create a temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        for chunk in response.iter_content(chunk_size=8192):
            temp_file.write(chunk)
        temp_file.close()
        return temp_file.name
    except requests.exceptions.RequestException as e:
        logger.error(f"Error downloading document: {e}")
        return None


def perform_mistral_ocr(file_path):
    """Send file to Mistral OCR API and extract text."""
    url = "https://api.mistral.ai/v1/ocr"
    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}"
    }

    logger.info("Sending file to Mistral OCR...")
    try:
        with open(file_path, 'rb') as f:
            files = {
                'file': f
            }
            data = {
                'model': 'mistral-ocr-latest'
            }
            # Timeout set to 120 seconds as OCR can be slow
            response = requests.post(url, headers=headers, files=files, data=data, timeout=120)

        if response.status_code != 200:
            logger.error(f"Mistral API failed: {response.status_code} - {response.text}")
            return None

        result = response.json()

        # Extract text/markdown from response
        # Structure depends on Mistral OCR response.
        # Assuming typical response structure where pages have markdown or text.
        # Based on documentation/examples (hypothetical if no specific docs provided,
        # but prompt says "Extract the raw text or markdown from the JSON response pages")

        full_text = ""
        if 'pages' in result:
            for page in result['pages']:
                # Prefer markdown, fallback to text if available?
                # Prompt says "Extract Markdown/Text"
                # Let's check for markdown first
                content = page.get('markdown', page.get('text', ''))
                full_text += content + "\n\n"

        return full_text.strip()

    except requests.exceptions.RequestException as e:
        logger.error(f"Error connecting to Mistral: {e}")
        return None
    except Exception as e:
        logger.error(f"Error processing Mistral response: {e}")
        return None


def update_paperless_document(doc_id, new_content):
    """Update the content of the document in Paperless."""
    url = f"{PAPERLESS_API_URL}/documents/{doc_id}/"
    payload = {
        "content": new_content
    }

    logger.info(f"Updating content for document {doc_id}...")
    try:
        response = requests.patch(url, headers=get_headers(), json=payload)
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Error updating document {doc_id}: {e}")
        return False


def remove_reocr_tag(doc_id, current_tags):
    """Remove the trigger tag from the document."""
    url = f"{PAPERLESS_API_URL}/documents/{doc_id}/"

    if TRIGGER_TAG_ID in current_tags:
        current_tags.remove(TRIGGER_TAG_ID)

    payload = {
        "tags": current_tags
    }

    logger.info(f"Removing tag {TRIGGER_TAG_ID} from document {doc_id}...")
    try:
        response = requests.patch(url, headers=get_headers(), json=payload)
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        logger.error(f"Error removing tag from document {doc_id}: {e}")
        return False


def main():
    logger.info("Starting Paperless-Mistral OCR Automation")

    documents = get_documents_to_process()
    if not documents:
        logger.info("No documents found with the ReOCR tag.")
        return

    logger.info(f"Found {len(documents)} documents to process.")

    for doc in documents:
        doc_id = doc.get("id")
        title = doc.get("title", "Unknown")
        download_path = doc.get("download_url")
        current_tags = doc.get("tags", [])

        logger.info(f"Processing Document ID: {doc_id} - Title: {title}")

        if not download_path:
            logger.error(f"No download URL for document {doc_id}. Skipping.")
            continue

        # Step 1: Download
        temp_file_path = download_document(download_path)
        if not temp_file_path:
            continue

        try:
            # Step 2: Mistral OCR
            ocr_text = perform_mistral_ocr(temp_file_path)

            if ocr_text:
                logger.info("OCR successful. Text extraction complete.")

                # Step 3: Update Paperless
                if update_paperless_document(doc_id, ocr_text):
                    logger.info("Paperless content updated successfully.")

                    # Step 4: Remove Tag
                    if remove_reocr_tag(doc_id, current_tags):
                        logger.info("ReOCR tag removed.")
                    else:
                        logger.warning("Failed to remove ReOCR tag.")
                else:
                    logger.warning("Failed to update Paperless content.")
            else:
                logger.warning("Mistral OCR returned no text or failed.")

        finally:
            # Cleanup
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
                logger.debug(f"Temporary file {temp_file_path} removed.")

    logger.info("Batch processing complete.")


if __name__ == "__main__":
    main()
