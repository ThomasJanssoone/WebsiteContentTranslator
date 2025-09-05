from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from transformers import pipeline
import torch
import io
import argparse
import os
import gradio as gr

# --- Configuration ---
MODEL_EN_FR = "Helsinki-NLP/opus-mt-en-fr"
MODEL_FR_EN = "Helsinki-NLP/opus-mt-fr-en"

# --- Global variables to hold the translation pipelines ---
translator_en_fr = None
translator_fr_en = None

def load_models():
    """
    Loads the translation models using Hugging Face's pipeline.
    It attempts to use a GPU if available, otherwise defaults to CPU.
    Returns True if models are loaded successfully, False otherwise.
    """
    global translator_en_fr, translator_fr_en
    try:
        print(f"Loading English to French translation model: {MODEL_EN_FR}...")
        # Use device=0 for GPU if available, else -1 for CPU
        device_id =  -1
        if device_id == 0:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("Using CPU for translation.")
            
        translator_en_fr = pipeline("translation", model=MODEL_EN_FR, device=device_id)
        print("English to French model loaded.")

        print(f"Loading French to English translation model: {MODEL_FR_EN}...")
        translator_fr_en = pipeline("translation", model=MODEL_FR_EN, device=device_id)
        print("French to English model loaded.")
        print("All models loaded successfully.")
        return True
    except Exception as e:
        print(f"Error loading translation models: {e}")
        print("Please ensure you have installed 'torch', 'transformers', and 'sentencepiece'.")
        print("You might also need to ensure your CUDA drivers are set up correctly if you intend to use a GPU.")
        return False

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
        return html_content # Return as-is if input is invalid or empty

    soup = BeautifulSoup(html_content, 'html.parser')
    
    def translate_node(element):
        # Check if the current element is a text node (NavigableString)
        if element.name is None: 
            original_text = str(element).strip()
            if original_text:
                try:
                    translated_result = translator_pipeline([original_text])[0]
                    translated_text = translated_result['translation_text']
                    # Replace the original text node with the translated text.
                    if str(element).strip() == original_text: 
                        element.replace_with(translated_text)
                except Exception as e:
                    print(f"Warning: Could not translate text '{original_text[:50]}...': {e}")
            return 

        # If the element is a tag, recurse into its children.
        for child in list(element.contents):
            translate_node(child)

    translate_node(soup)
    return str(soup)

def forward_backward_translate_and_check(html_content, en_fr_translator, fr_en_translator):
    """
    Performs a round-trip translation (English -> French -> English) to assess meaning preservation.
    It returns the French translated HTML, a status message, and the back-translated English HTML.

    Args:
        html_content (str): The original English HTML content.
        en_fr_translator: The pipeline for English to French translation.
        fr_en_translator: The pipeline for French to English translation.

    Returns:
        tuple: A tuple containing:
            - str: The French translated HTML content.
            - str: A status message ("PASSED" or "FAILED") indicating the check result.
            - str: The back-translated English HTML content (for display).
    """
    if not html_content or not isinstance(html_content, str):
        return html_content, "N/A (No content)", html_content

    print(f"\n--- Performing Forward-Backward Translation Check ---")
    
    print("  Step 1: Translating English to French...")
    translated_fr_html = translate_html_content(html_content, en_fr_translator)
    
    print("  Step 2: Translating French back to English...")
    back_translated_en_html = translate_html_content(translated_fr_html, fr_en_translator)

    # Extract plain text for comparison
    original_soup = BeautifulSoup(html_content, 'html.parser')
    original_text_only = original_soup.get_text(separator=' ', strip=True)

    back_translated_soup = BeautifulSoup(back_translated_en_html, 'html.parser')
    back_translated_text_only = back_translated_soup.get_text(separator=' ', strip=True)

    if original_text_only.lower() == back_translated_text_only.lower():
        check_result = "PASSED"
        print("  Check Result: PASSED (Meaning appears to be preserved)")
    else:
        check_result = "FAILED"
        print("  Check Result: FAILED (Potential meaning loss detected)")
        print(f"    Original Text Snippet: '{original_text_only[:100]}...'")
        print(f"    Back-Translated Text Snippet: '{back_translated_text_only[:100]}...'")

    return translated_fr_html, check_result, back_translated_en_html

def process_csv_data(output_dataframe):
    """
    Processes the CSV data, performs translations, and returns the results.
    This function is designed to be called by the Gradio interface.

    Args:
        csv_file_content_bytes (bytes): The content of the uploaded CSV file as bytes.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: The DataFrame with translated content and check results.
            - list: A list of dictionaries, each containing comparison data for 'body_html' fields.
            - str: An error message if processing fails, otherwise None.
    """
    print(f"Processing uploaded CSV data : {output_dataframe.head()}... (truncated for display), type: {type(output_dataframe)}")
    if translator_en_fr is None or translator_fr_en is None:
        return None, None, "Translation models not loaded. Please restart the application."


    # Ensure necessary columns exist
    if 'Translated content' not in output_dataframe.columns:
        output_dataframe['Translated content'] = ""
    if 'Forward-Backward Check' not in output_dataframe.columns:
        output_dataframe['Forward-Backward Check'] = ""

    comparison_data_for_display = [] # To store data for the comparison view

    print("\n--- Starting Translation Process ---")
    for index, row in output_dataframe.iterrows():
        # Only translate 'body_html' fields that have default content
        if row['Field'] == 'body_html' and pd.notna(row['Default content']) and isinstance(row['Default content'], str):
            default_content = row['Default content']
            
            # Perform the forward-backward translation and get the check result.
            translated_fr_html, check_result, back_translated_en_html = forward_backward_translate_and_check(
                default_content, 
                translator_en_fr, 
                translator_fr_en
            )

            output_dataframe.loc[index, 'Translated content'] = translated_fr_html
            output_dataframe.loc[index, 'Forward-Backward Check'] = check_result
            print(f"Row {index} processed: Check Status - {check_result}")
            print(f"  Original HTML Snippet: '{default_content}...'")
            print(f"  Translated (FR) HTML Snippet: '{translated_fr_html}...'")
            # Store data for the comparison view
            comparison_data_for_display.append({
                "Index": index,
                "Check Status": check_result,
                "Original HTML": default_content,
                "Translated (FR) HTML": translated_fr_html, # Use the French translation here
                "Back-Translated (EN) HTML": back_translated_en_html
            })
            print("--------------------------------------------------")
        elif row['Field'] != 'body_html':
            # For other fields, copy default content to translated content.
            # Modify this if other fields also need translation.
            output_dataframe.loc[index, 'Translated content'] = row['Default content']
    print("--- Translation Process Finished ---")

    return output_dataframe, comparison_data_for_display, None

def load_and_display_csv(file_data):
    """
    Handles the CSV upload event: reads the CSV, displays it, and stores its raw content.
    Returns: DataFrame for display, None for comparison, status message, None for download, CSV bytes for state.
    """
    print(f"Loading CSV data : {file_data[:50]}... (truncated for display), type: {type(file_data)}")
    if not file_data:
        return None, None, "Please upload a CSV file.", None, None # Return None for all outputs
    if isinstance(file_data, str):
        filename = Path(file_data).name
        print(f"Uploaded file path: {file_data}, filename extracted: {filename}")
    else:
        raise ValueError("Invalid file data type.")
    if not filename.lower().endswith('.csv'):
        return None, None, "Error: Please upload a valid CSV file.", None

    # Now, parse and display the CSV
    try:
        # csv_content_str = csv_content_bytes.decode('utf-8')
        df = pd.read_csv(filename)
            # filename,
        #     sep=',', quotechar='"', escapechar='"', skipinitialspace=True
        # )
        # Clear other outputs when a new file is loaded
        status_msg = "CSV loaded. Click 'Process Translation' to begin."
        comparison_data = None # Clear comparison data
        output_csv_content = None # Clear download content
        # Return DataFrame for display, None for comparison table, status, None for download, and CSV bytes for state
        return df, None, status_msg, None 

    except Exception as e:
        return None, None, f"Error reading CSV data: {e}. Please ensure the CSV is correctly formatted, especially fields containing HTML with quotes.", None


def translate_and_display_results(output_dataframe):
    """
    Triggers translation using the provided CSV content and displays results.
    This function is called when the 'Process Translation' button is clicked.
    Returns: status message, DataFrame for display, comparison data, CSV content for download, CSV bytes for state.
    """
    print(f"Translating CSV data : {output_dataframe.head()}... (truncated for display), type: {type(output_dataframe)}")
    if output_dataframe is None:
        return "Please load a CSV file first.", None, None, None, None

    # Reuse the existing process_csv_data function which expects bytes
    processed_df, comparison_data, error_message = process_csv_data(output_dataframe)

    if error_message:
        return f"Error: {error_message}", None, None, None, None

    # Convert DataFrame to CSV content for download
    # output_csv_buffer = io.StringIO()
    # processed_df.to_csv(output_csv_buffer, index=False)
    # output_csv_content = output_csv_buffer.getvalue()
    output_dataframe.to_csv("translated_output.csv", index=False)
    status_msg = "Translation complete. View results below."
    # Return status, processed df, comparison data, CSV for download, and the original bytes back to state (to keep it available)
    return status_msg, processed_df, comparison_data, None, None


def create_gradio_interface():
    """
    Creates and returns the Gradio interface.
    """
    with gr.Blocks() as demo:
        gr.Markdown("# Website Content Translator")
        gr.Markdown("Upload your CSV file, and the application will translate the `body_html` fields from English to French using local LLMs. A forward-backward translation check is performed to assess meaning preservation.")

        with gr.Row():
            input_csv = gr.File(label="Upload CSV File", file_types=[".csv"])
            # This gr.File component will be used for downloading the CSV.
            # It will be populated with the CSV content as bytes.
            output_csv_download_component = gr.File(label="Download Translated CSV", interactive=False, file_count="single")

        output_status = gr.Textbox(label="Processing Status", interactive=False)
        
        # State to hold the raw CSV content bytes after upload
        csv_content_state = gr.State(value=None)

        # Tabs for different views
        with gr.Tabs():
            with gr.TabItem("Translated Data Table"):
                output_dataframe = gr.DataFrame(label="Processed Data", interactive=False)

            with gr.TabItem("Translation Comparison View"):
                gr.Markdown("### Compare Original, Translated, and Back-Translated HTML Content")
                comparison_table = gr.DataFrame(
                    headers=["Index", "Check Status", "Original HTML", "Translated (FR) HTML", "Back-Translated (EN) HTML"],
                    datatype=["number", "str", "html", "html", "html"],
                    interactive=False,
                    label="HTML Comparison"
                )
                # State variable to hold comparison data structure for potential future use or debugging
                comparison_data_hidden = gr.State(value=[]) 

        # Button to trigger translation after CSV is loaded
        process_button = gr.Button("Process Translation")
        
        # Event handler for file upload
        input_csv.upload(
            fn=load_and_display_csv,
            inputs=[input_csv],
            # Outputs: DataFrame, Comparison Data, Status, Download Component, State Variable
            outputs=[output_dataframe, comparison_table, output_status, output_csv_download_component]
        )

        # Event handler for the process button
        process_button.click(
            fn=translate_and_display_results,
            inputs=[output_dataframe], # Use the state variable holding CSV bytes
            # Outputs: Status, DataFrame, Comparison Data, Download Component, State Variable
            outputs=[output_status, output_dataframe, comparison_table, output_csv_download_component, comparison_data_hidden]
        )
        
    return demo

# --- Main execution block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Website Content Translator Gradio App.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio shareable link.")
    args = parser.parse_args()

    # Load models before launching the Gradio interface
    if not load_models():
        print("Failed to load models. Exiting.")
        exit(1)

    # Create and launch the Gradio interface
    print("Launching Gradio interface...")
    interface = create_gradio_interface()
    interface.launch(share=args.share)