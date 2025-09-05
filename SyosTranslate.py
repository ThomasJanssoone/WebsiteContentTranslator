import argparse
import pandas as pd
from bs4 import BeautifulSoup
from transformers import pipeline
import torch
import io # To read the string as a file

# --- Configuration ---
# Using Helsinki-NLP models which are efficient for translation and can run locally.
# MODEL_EN_FR: English to French translation model
# MODEL_FR_EN: French to English translation model
MODEL_EN_FR = "Helsinki-NLP/opus-mt-en-fr"
MODEL_FR_EN = "Helsinki-NLP/opus-mt-fr-en"

# --- Initialize Translation Pipelines ---
# Loading models can take time and memory. This is done once at the start.
# 'device=0' attempts to use the GPU if available, otherwise defaults to CPU ('device=-1').
try:
    print(f"Loading English to French translation model: {MODEL_EN_FR}...")
    # The 'translation' pipeline is suitable for sequence-to-sequence tasks like translation.
    translator_en_fr = pipeline("translation", model=MODEL_EN_FR, device=-1 if torch.cuda.is_available() else -1)
    print("English to French model loaded.")

    print(f"Loading French to English translation model: {MODEL_FR_EN}...")
    translator_fr_en = pipeline("translation", model=MODEL_FR_EN, device=-1 if torch.cuda.is_available() else -1)
    print("French to English model loaded.")
    print("All models loaded successfully.")

except Exception as e:
    print(f"Error loading translation models: {e}")
    print("Please ensure you have installed 'torch', 'transformers', and 'sentencepiece'.")
    print("You might also need to ensure your CUDA drivers are set up correctly if you intend to use a GPU.")
    # Exit the script if models cannot be loaded, as translation is the core task.
    exit()

# --- Function to translate text within HTML structure ---
def translate_html_content(html_content, translator_pipeline):
    """
    Translates the text content within an HTML string using a given Hugging Face pipeline.
    It preserves the HTML structure by traversing the BeautifulSoup object and translating
    only the text nodes (NavigableString).

    Args:
        html_content (str): The HTML string to translate.
        translator_pipeline: The Hugging Face translation pipeline object.

    Returns:
        str: The HTML string with translated text content.
    """
    if not html_content or not isinstance(html_content, str):
        return html_content # Return as-is if input is invalid

    # Parse the HTML content using BeautifulSoup
    soup = BeautifulSoup(html_content, 'html.parser')
    
    # Recursive function to traverse the HTML tree and translate text nodes
    def translate_node(element):
        # Check if the current element is a text node (NavigableString)
        if element.name is None: 
            original_text = str(element).strip() # Get the text content and strip whitespace
            if original_text: # Proceed only if there's actual text to translate
                try:
                    # Use the translator pipeline. It expects a list of strings.
                    # The output is a list of dictionaries, where each dictionary contains 'translation_text'.
                    translated_result = translator_pipeline([original_text])[0]
                    translated_text = translated_result['translation_text']
                    
                    # Replace the original text node with the translated text.
                    # We ensure we are replacing the correct node by checking its content.
                    if str(element).strip() == original_text: 
                        element.replace_with(translated_text)
                except Exception as e:
                    print(f"Warning: Could not translate text '{original_text[:50]}...': {e}")
                    # If translation fails for a specific text node, we leave it as is.
                    pass 
            return # Stop recursion for text nodes

        # If the element is a tag (e.g., <div>, <p>, <span>), recurse into its children.
        # We iterate over a copy of the children list because `replace_with` modifies the list during iteration.
        for child in list(element.contents):
            translate_node(child)

    # Start the recursive translation process from the root of the parsed HTML
    translate_node(soup)
    
    # Return the modified HTML as a string
    return str(soup)

# --- Function to perform forward-backward translation and check ---
def forward_backward_translate_and_check(html_content, en_fr_translator, fr_en_translator):
    """
    Performs a round-trip translation (English -> French -> English) to assess meaning preservation.
    It returns the French translated HTML and a status message indicating the check result.

    Args:
        html_content (str): The original English HTML content.
        en_fr_translator: The pipeline for English to French translation.
        fr_en_translator: The pipeline for French to English translation.

    Returns:
        tuple: A tuple containing:
            - str: The French translated HTML content.
            - str: A status message ("PASSED" or "FAILED") indicating the check result.
    """
    if not html_content or not isinstance(html_content, str):
        return html_content, "N/A (No content)"

    print(f"\n--- Performing Forward-Backward Translation Check ---")
    
    # 1. Translate English to French
    print("  Step 1: Translating English to French...")
    translated_fr_html = translate_html_content(html_content, en_fr_translator)
    
    # 2. Translate French back to English
    print("  Step 2: Translating French back to English...")
    back_translated_en_html = translate_html_content(translated_fr_html, fr_en_translator)

    # 3. Basic Check: Compare original English text with back-translated English text
    # Extract plain text from both original and back-translated HTML for comparison.
    # Using get_text(separator=' ', strip=True) helps normalize the text for comparison.
    original_soup = BeautifulSoup(html_content, 'html.parser')
    original_text_only = original_soup.get_text(separator=' ', strip=True)

    back_translated_soup = BeautifulSoup(back_translated_en_html, 'html.parser')
    back_translated_text_only = back_translated_soup.get_text(separator=' ', strip=True)

    # A simple check: compare the lowercase versions of the extracted texts.
    # More sophisticated NLP techniques could be used for a deeper semantic comparison.
    if original_text_only.lower() == back_translated_text_only.lower():
        check_result = "PASSED"
        print("  Check Result: PASSED (Meaning appears to be preserved)")
    else:
        check_result = "FAILED"
        print("  Check Result: FAILED (Potential meaning loss detected)")
        # Print snippets for debugging if the check fails
        print(f"    Original Text Snippet: '{original_text_only[:100]}...'")
        print(f"    Back-Translated Text Snippet: '{back_translated_text_only[:100]}...'")

    return translated_fr_html, check_result

# --- Main execution block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Website Content Translator Gradio App.")
    parser.add_argument('--input', type=str, required=True, help="Path to the input CSV file.")
    args = parser.parse_args()
    input_filename = args.input
    print(f"Reading input CSV file: {input_filename}")
    # Read the CSV data into a pandas DataFrame
    # io.StringIO is used to treat the string data as a file.
    df = pd.read_csv(input_filename)

    # Add a new column to store the result of the forward-backward check.
    df['Forward-Backward Check'] = ""

    # --- Process the DataFrame ---
    # Iterate through each row to perform translations on 'body_html' fields.
    for index, row in df.iterrows():
        # We only want to translate fields marked as 'body_html' and that have content.
        if row['Field'] == 'body_html' and pd.notna(row['Default content']) and isinstance(row['Default content'], str):
            default_content = row['Default content']
            
            # Perform the forward-backward translation and get the check result.
            translated_fr_html, check_result = forward_backward_translate_and_check(
                default_content, 
                translator_en_fr, 
                translator_fr_en
            )
            
            # Update the 'Translated content' column with the French translation.
            df.loc[index, 'Translated content'] = translated_fr_html
            # Record the result of the forward-backward check.
            df.loc[index, 'Forward-Backward Check'] = check_result
            
        elif row['Field'] != 'body_html':
            # For fields other than 'body_html', we assume they are not meant for translation
            # or are already in the target locale. We copy the 'Default content' to 'Translated content'.
            # If you intended to translate other fields like 'title' or 'meta_description',
            # you would add specific logic here.
            df.loc[index, 'Translated content'] = row['Default content']

    # --- Output the Result ---
    # Use io.StringIO to capture the DataFrame's output as a CSV string.
    df.to_csv(f"translated_{input_filename}", index=False)

    print("\n--- Final CSV Output with Translations ---")
    print(f"Translated CSV file created: translated_{input_filename}")
