# Website Content Translator

This application translates website content from a CSV file using local Large Language Models (LLMs) for English to French translation. It preserves HTML tags within the `body_html` field and includes a forward-backward translation check to help ensure meaning is retained.

## Features

-   **CSV Upload:** Upload your website content in CSV format.
-   **Local LLM Translation:** Uses Hugging Face's `Helsinki-NLP/opus-mt-en-fr` for English to French translation.
-   **HTML Preservation:** Translates text content within HTML tags, keeping the structure intact.
-   **Forward-Backward Translation Check:** Translates content to French and then back to English to verify meaning.
-   **Gradio Interface:** User-friendly web interface for uploading files and viewing results.
-   **Download Translated CSV:** Option to download the processed CSV with translated content.
-   **Translation Comparison View:** A tab to visually compare original, translated, and back-translated HTML snippets.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd website-content-translator
    ```
    (Replace `<repository_url>` with the actual URL if you host this code.)

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    ```bash
    pip install pandas torch transformers sentencepiece beautifulsoup4 gradio
    ```
    *   **`torch`**: PyTorch is required for Hugging Face models. Ensure you install the correct version for your system (CPU or GPU). Visit [pytorch.org](https://pytorch.org/) for specific installation commands if needed.
    *   **`transformers`**: Hugging Face's library for accessing pre-trained models.
    *   **`sentencepiece`**: A subword tokenizer used by many transformer models.
    *   **`beautifulsoup4`**: For parsing and manipulating HTML.
    *   **`gradio`**: For creating the web interface.

## Running the Application

1.  **Save the Python code:** Save the provided Python script as `app.py` in your project directory.
2.  **Launch the Gradio app:**
    ```bash
    python app.py
    ```
    If you want to create a public, shareable link (for temporary use), run:
    ```bash
    python app.py --share
    ```

3.  **Access the interface:**
    Open your web browser and navigate to the local URL provided by Gradio (usually `http://127.0.0.1:7860/`).

4.  **Use the interface:**
    *   **Upload CSV:** Click on "Upload CSV File" and select your `.csv` file.
    *   **Process Translation:** Click the "Process Translation" button.
    *   **View Results:**
        *   **Translated Data Table:** Shows the entire processed CSV data in a table format.
        *   **Translation Comparison View:** For `body_html` fields, this tab displays the original English HTML, the French translation, and the back-translated English HTML side-by-side, along with the check status.
    *   **Download CSV:** After processing, the "Download Translated CSV" button will become active, allowing you to download the results.

## CSV Format

The application expects a CSV file with at least the following columns:
-   `Type`
-   `Identification`
-   `Field` (The script specifically targets rows where `Field` is `body_html` for translation)
-   `Locale`
-   `Market`
-   `Status`
-   `Default content` (This column should contain the English text, potentially with HTML tags)
-   `Translated content` (This column will be populated by the script)
-   `Forward-Backward Check` (This column will be populated with the check status: PASSED/FAILED/N/A)

## Notes

-   **Model Loading:** The first time you run the script, the translation models will be downloaded. This may take some time depending on your internet connection. Subsequent runs will use the cached models.
-   **Resource Usage:** Translation models can be memory-intensive. Ensure your system has sufficient RAM. Using a GPU (`device=0`) will significantly speed up translation if available.
-   **Translation Quality:** The quality of translation depends on the chosen models. `Helsinki-NLP/opus-mt` models are generally good for many language pairs but might not be perfect for highly nuanced or technical content.
-   **HTML Complexity:** While `BeautifulSoup` helps, extremely complex or malformed HTML might cause issues during parsing or translation.
-   **Error Handling:** Basic error handling is included for file operations and model loading.

