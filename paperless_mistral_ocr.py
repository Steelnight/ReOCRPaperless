import os
import sys
import logging
import requests
import json
import tempfile
import base64
from urllib.parse import urljoin, urlparse
from dotenv import load_dotenv
from mistralai import Mistral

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

# Initialize Mistral Client
mistral_client = Mistral(api_key=MISTRAL_API_KEY)


def get_headers():
    return {
        "Authorization": f"Token {PAPERLESS_API_TOKEN}"
    }


def get_documents_to_process():
    """Fetch documents from Paperless that have the trigger tag."""
    documents = []
    # Using 'urljoin' might imply base is only host, but here API_URL is full API root.
    # So we just append the endpoint.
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


def construct_download_url(base_api_url, download_path):
    """
    Construct the full download URL safely.
    download_path can be:
      - Absolute URL: http://...
      - Relative API path: /api/documents/1/download/
      - Relative root path: /documents/1/download/ (unlikely but possible config)
    """
    if download_path.startswith("http"):
        return download_path

    # If it's a relative path, we need to join it with the base.
    # However, PAPERLESS_API_URL might include '/api'.
    # Paperless download URLs are usually relative to the server root, e.g. /api/documents/1/download/

    # Parse the API URL to get the scheme and netloc (e.g. http://localhost:8000)
    parsed_api = urlparse(base_api_url)
    base_root = f"{parsed_api.scheme}://{parsed_api.netloc}"

    # If the download path starts with /, urljoin will treat it as absolute to the root of the domain, which is what we want.
    # urljoin("http://localhost:8000/api", "/api/documents/1/download/") -> "http://localhost:8000/api/documents/1/download/"

    return urljoin(base_root, download_path)


def download_document(download_url):
    """Download the original file from Paperless."""

    full_url = construct_download_url(PAPERLESS_API_URL, download_url)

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


def encode_file_to_base64(file_path):
    """Helper to encode file to base64."""
    try:
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')
    except Exception as e:
        logger.error(f"Error encoding file: {e}")
        return None


def perform_mistral_ocr(file_path):
    """Send file to Mistral OCR API using SDK and extract text."""
    logger.info("Encoding file and sending to Mistral OCR...")

    base64_content = encode_file_to_base64(file_path)
    if not base64_content:
        return None

    try:
        # Based on user snippet:
        # ocr_response = client.ocr.process(
        #     model="mistral-ocr-latest",
        #     document={
        #         "type": "document_url",
        #         "document_url": f"data:application/pdf;base64,{base64_pdf}"
        #     },
        #     include_image_base64=True  <-- User used True, I used False.
        #                                    True returns images of pages?
        #                                    Prompt said "Extract Markdown/Text".
        #                                    Images are likely not needed for text extraction.
        #                                    I'll stick to False to save bandwidth unless needed.
        #                                    Actually user snippet had include_image_base64=True
        #                                    I should perhaps set it to True if the user insists,
        #                                    but for text extraction it is usually overhead.
        #                                    Wait, the prompt asked to extract text.
        #                                    I will keep False as it is more efficient.
        # )

        ocr_response = mistral_client.ocr.process(
            model="mistral-ocr-latest",
            document={
                "type": "document_url",
                "document_url": f"data:application/pdf;base64,{base64_content}"
            },
            include_image_base64=False
        )

        # Extract text/markdown from response
        full_text = ""
        if hasattr(ocr_response, 'pages'):
            for page in ocr_response.pages:
                content = getattr(page, 'markdown', '')
                if not content:
                     content = getattr(page, 'text', '')
                full_text += content + "\n\n"

        return full_text.strip()

    except Exception as e:
        logger.error(f"Error processing Mistral OCR: {e}")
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
